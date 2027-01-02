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

use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, OnceLock};

use crossbeam::queue::ArrayQueue;

use super::batch_stream::{BatchStream, NO_COUNTER_NOTIFY, RenderCmd};
use super::render_thread::RenderThread;
use super::threaded_pipeline::ThreadedPipeline;
use super::threaded_resources::{
    CounterEventPool, CounterSlotPool, ThreadedCounterEvent, ThreadedImageArray, ThreadedProgram,
    ThreadedSampler, ThreadedTexture, ThreadedTextureArray, clear_tls_counter_events,
    pop_tls_counter_event,
};
use crate::enums::*;
use crate::traits::*;
use crate::types::*;

/// Callback that schedules a background closure on the backend's worker pool.
pub type BackgroundActionFn = Arc<dyn Fn(Box<dyn FnOnce() + Send>, bool) + Send + Sync>;

/// Callback that queries `(mapped_ptr_addr, byte_size, is_host_coherent)` for
/// a persistently mapped `BufferAccess::STREAM` ring buffer off the render thread.
pub type StreamBufferMappedPtrFn =
    Arc<dyn Fn(BufferHandle) -> Option<(usize, usize, bool)> + Send + Sync>;

/// Callback that performs a non-blocking read of `[offset, offset + size)` from
/// an already-retired readback snapshot off the render thread.
pub type RetiredBufferReadFn = Arc<dyn Fn(BufferHandle, i32, i32) -> Option<Vec<u8>> + Send + Sync>;

/// Optional direct thread-safe hooks for backends with off-thread sync.
///
/// Used by backends whose synchronization and background compilation primitives
/// (e.g. Vulkan 1.2 timeline semaphores and thread-safe `VkDevice` worker
/// pools) can run off the render thread without stalling command recording.
pub struct DirectBackendHooks {
    /// Wait for guest sync `id` on the calling thread once `create_sync(id)` has
    /// executed on the render thread.
    pub wait_sync: Arc<dyn Fn(u64) + Send + Sync>,
    /// Adjust the backend's lock-free count of guest threads actively waiting
    /// in [`BackendRenderer::wait_sync`] (`+1` before `wait_sync_created`,
    /// `-1` on exit via an unwind-safe guard).
    pub note_guest_sync_waiter: Arc<dyn Fn(i32) + Send + Sync>,
    /// Lock-free query of the current completed GPU sync number.
    pub get_current_sync: Arc<dyn Fn() -> u64 + Send + Sync>,
    /// Lock-free [`BackendRenderer::get_cleanup_sync`].
    pub get_cleanup_sync: Arc<dyn Fn() -> u64 + Send + Sync>,
    /// Dispatch a background action (e.g. async shader/pipeline compilation)
    /// directly onto the backend's worker pool without touching the render thread.
    pub background_action: BackgroundActionFn,
    /// Read buffer bytes directly on the calling thread after `wait_sync` has
    /// already guaranteed GPU completion, bypassing the render-thread command
    /// stream and avoiding mid-frame flushes.
    pub get_buffer_data_synced: Arc<dyn Fn(BufferHandle, i32, i32) -> Vec<u8> + Send + Sync>,
    /// Non-blocking read of `[offset, offset + size)` from an already-retired
    /// readback snapshot on the calling thread without touching `BatchStream`.
    pub try_get_retired_buffer_data: RetiredBufferReadFn,
    /// Query a buffer's immutable Vulkan 64-bit device address directly on the
    /// calling thread without flushing or synchronizing the render thread.
    /// Returns `Some(addr)` whenever the handle exists (even if `addr == 0`),
    /// and `None` only when the handle is absent from the backend registry.
    pub get_buffer_device_address: Arc<dyn Fn(BufferHandle) -> Option<u64> + Send + Sync>,
    /// Query `(mapped_ptr_addr, byte_size, is_host_coherent)` for a persistently
    /// mapped `BufferAccess::STREAM` ring buffer directly on the calling thread
    /// without flushing or synchronizing the render thread.
    pub get_stream_buffer_mapped_ptr: StreamBufferMappedPtrFn,
    /// Query live `(used_vram_mib, budget_vram_mib)` on the calling thread
    /// without stalling the render thread (cached at 4 Hz by the backend).
    pub vram_usage_mib: Arc<dyn Fn() -> (u64, u64) + Send + Sync>,
    /// Lock-free query of cumulative VRAM overflow spill bytes.
    pub vram_spill_bytes: Arc<dyn Fn() -> u64 + Send + Sync>,
    /// Lock-free query of the VRAM that is held for small resources but not in use.
    pub vram_suballocator_free_bytes: Arc<dyn Fn() -> u64 + Send + Sync>,
    /// Lock-free query of whether foreground PSO compilation is active.
    pub is_foreground_pso_compiling: Arc<dyn Fn() -> bool + Send + Sync>,
    /// Lock-free query of whether [`BackendRenderer::update_counters`] has completed
    /// GPU counter spans or newly retired submissions to process.
    pub has_ready_counters: Arc<dyn Fn() -> bool + Send + Sync>,
    /// Lock-free claim check used by [`ThreadedRenderer`]'s
    /// [`BackendRenderer::update_counters`] to deduplicate in-flight
    /// `RenderCmd::UpdateCounters` pushes per retired GPU submission or newly
    /// ready counter span.
    pub try_claim_counter_update: Arc<dyn Fn() -> bool + Send + Sync>,
    /// Lock-free monotonic generation bumped whenever any backend counter event
    /// finishes resolving (`u64::MAX` disables skipping).
    pub resolved_counter_generation: Arc<dyn Fn() -> u64 + Send + Sync>,
    /// Start saving the backend's caches to disk without waiting for it.
    pub flush_caches: Arc<dyn Fn() + Send + Sync>,
    /// Make the backend skip all rendering from now on, including commands that
    /// are already queued. Must not wait for the render thread.
    pub begin_shutdown: Arc<dyn Fn() + Send + Sync>,
    /// Save whatever the backend's caches gained since the last save, on the
    /// calling thread. Called once the render thread is gone.
    pub finish_caches: Arc<dyn Fn() + Send + Sync>,
}

/// Optional per-thread `(on_enter, on_exit)` hooks invoked around blocking
/// [`BackendRenderer::wait_sync`] calls on the calling thread.
///
/// Used by HLE guest CPU worker threads to lend their exclusive virtual core
/// slot while blocked in a GPU sync wait (e.g. from a memory-protection trap /
/// `Buffer::external_flush`) and immediately reclaim (or re-acquire) it before
/// returning to guest execution.
pub type GuestSyncWaitHooks = (fn() -> usize, fn(usize));

thread_local! {
    static GUEST_SYNC_WAIT_HOOKS: std::cell::Cell<Option<GuestSyncWaitHooks>> =
        const { std::cell::Cell::new(None) };
}

/// Registers (or clears when `None`) the calling thread's
/// [`GuestSyncWaitHooks`] invoked around blocking
/// [`BackendRenderer::wait_sync`] calls, returning the previous hooks.
#[must_use]
pub fn set_guest_sync_wait_hooks(hooks: Option<GuestSyncWaitHooks>) -> Option<GuestSyncWaitHooks> {
    GUEST_SYNC_WAIT_HOOKS.with(|cell| cell.replace(hooks))
}

/// RAII guard invoking the calling thread's registered [`GuestSyncWaitHooks`]
/// around blocking [`BackendRenderer::wait_sync`] calls, ensuring the exit
/// hook runs strictly before returning (including on unwind).
struct GuestSyncCoreLendGuard {
    on_exit: Option<(fn(usize), usize)>,
}

impl GuestSyncCoreLendGuard {
    #[inline]
    fn enter() -> Self {
        let on_exit = GUEST_SYNC_WAIT_HOOKS
            .with(std::cell::Cell::get)
            .map(|(on_enter, on_exit)| (on_exit, on_enter()));
        Self { on_exit }
    }
}

impl Drop for GuestSyncCoreLendGuard {
    #[inline]
    fn drop(&mut self) {
        if let Some((on_exit, token)) = self.on_exit.take() {
            on_exit(token);
        }
    }
}

/// RAII guard advertising an active guest [`BackendRenderer::wait_sync`] caller
/// to the backend across both `BatchStream::wait_sync_created` and the GPU
/// timeline wait, decrementing cleanly even on unwind.
struct GuestSyncWaitGuard<'a>(&'a (dyn Fn(i32) + Send + Sync));

impl<'a> GuestSyncWaitGuard<'a> {
    #[inline]
    fn new(note: &'a (dyn Fn(i32) + Send + Sync)) -> Self {
        note(1);
        Self(note)
    }
}

impl Drop for GuestSyncWaitGuard<'_> {
    #[inline]
    fn drop(&mut self) {
        (self.0)(-1);
    }
}

fn wait_sync_diag_enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| std::env::var_os("RYUJINX_DIAG_STATS").is_some())
}

static WAIT_SYNC_CALLS: AtomicU64 = AtomicU64::new(0);
static WAIT_SYNC_CREATED_NS: AtomicU64 = AtomicU64::new(0);
static WAIT_SYNC_GPU_NS: AtomicU64 = AtomicU64::new(0);

/// Emit the `ThreadedRenderer::wait_sync` split (`wait_created` vs `gpu_wait`)
/// when `RYUJINX_DIAG_STATS=1`, resetting accumulators so periodic dumps and
/// shutdown never double-report.
#[allow(clippy::cast_precision_loss)]
fn dump_wait_sync_diag_stats() {
    if !wait_sync_diag_enabled() {
        return;
    }
    let calls = WAIT_SYNC_CALLS.swap(0, Ordering::Relaxed);
    let created_ns = WAIT_SYNC_CREATED_NS.swap(0, Ordering::Relaxed);
    let gpu_ns = WAIT_SYNC_GPU_NS.swap(0, Ordering::Relaxed);
    if calls > 0 {
        eprintln!(
            "[diag-wait-sync] calls={calls} wait_created={:.1}ms gpu_wait={:.1}ms total={:.1}ms",
            created_ns as f64 / 1e6,
            gpu_ns as f64 / 1e6,
            created_ns.saturating_add(gpu_ns) as f64 / 1e6,
        );
    }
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
    /// Direct off-thread `BackendRenderer::create_sampled_texture`.
    pub create_sampled_texture: Arc<dyn Fn(TextureCreateInfo) -> R::Texture + Send + Sync>,
    /// Direct off-thread `BackendRenderer::create_texture_with_caps`.
    pub create_texture_with_caps:
        Arc<dyn Fn(TextureCreateInfo, bool, TextureHostCaps) -> R::Texture + Send + Sync>,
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

/// Maximum recycled `AsyncCounterSlot` allocations kept per thread-safe
/// [`ThreadedRenderer`].
const COUNTER_SLOT_POOL_CAPACITY: usize = 4096;

/// The top-level threaded renderer proxy.
pub struct ThreadedRenderer<R: BackendRenderer + 'static> {
    stream: Arc<BatchStream<R>>,
    pipeline: ThreadedPipeline<R>,
    window: ThreadedWindow<R>,
    hooks: Option<DirectBackendHooks>,
    direct_resources: Option<DirectResourceHooks<R>>,
    counter_slot_pool: Option<CounterSlotPool<R>>,
    counter_event_pool: Option<CounterEventPool<R>>,
    cached_caps: OnceLock<Capabilities>,
    cached_hw_info: OnceLock<HardwareInfo>,
    cached_host_buffers_cached: OnceLock<bool>,
    cached_all_buffers_host_visible: OnceLock<bool>,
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
        let counter_slot_pool =
            direct_reads.then(|| Arc::new(ArrayQueue::new(COUNTER_SLOT_POOL_CAPACITY)));
        let counter_event_pool =
            direct_reads.then(|| Arc::new(ArrayQueue::new(COUNTER_SLOT_POOL_CAPACITY)));
        Self {
            pipeline: ThreadedPipeline::with_stream(Arc::clone(&stream)),
            window: ThreadedWindow::with_stream(Arc::clone(&stream)),
            stream,
            hooks,
            direct_resources,
            counter_slot_pool,
            counter_event_pool,
            cached_caps: OnceLock::new(),
            cached_hw_info: OnceLock::new(),
            cached_host_buffers_cached: OnceLock::new(),
            cached_all_buffers_host_visible: OnceLock::new(),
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
        Self::from_thread(Arc::new(RenderThread::new_backend(factory)), None, None)
    }

    /// Spawn the render thread taking ownership of an already-constructed `Send`
    /// backend renderer `renderer` (e.g. a pre-initialized `VulkanRenderer`).
    #[must_use]
    pub fn from_existing(renderer: R) -> Self
    where
        R: Send + 'static,
    {
        Self::from_thread(
            Arc::new(RenderThread::from_existing_backend(renderer)),
            None,
            None,
        )
    }

    /// Spawn the render thread taking ownership of `renderer` with optional
    /// direct thread-safe backend hooks (e.g. lock-free Vulkan timeline waits
    /// and worker-pool shader compilation).
    #[must_use]
    pub fn from_existing_with_hooks(renderer: R, hooks: Option<DirectBackendHooks>) -> Self
    where
        R: Send + 'static,
    {
        Self::from_thread(
            Arc::new(RenderThread::from_existing_backend(renderer)),
            hooks,
            None,
        )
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
            Arc::new(RenderThread::from_existing_backend(renderer)),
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
        let thread = Arc::new(RenderThread::try_new_backend(factory)?);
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
        if let Some(ref pool) = self.counter_event_pool {
            clear_tls_counter_events::<R>(pool);
            while pool.pop().is_some() {}
        }
        if let Some(ref pool) = self.counter_slot_pool {
            while pool.pop().is_some() {}
        }
        if !self.shut_down.swap(true, Ordering::AcqRel) {
            dump_wait_sync_diag_stats();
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
            self.stream
                .invoke_tagged(10, move |r| r.create_texture(info))
        };
        ThreadedTexture::with_stream(Arc::new(backend), Arc::clone(&self.stream), width, height)
    }

    fn create_sampled_texture(&self, info: TextureCreateInfo) -> Self::Texture {
        let (width, height) = (info.width, info.height);
        let backend = if let Some(ref direct) = self.direct_resources {
            (direct.create_sampled_texture)(info)
        } else {
            self.stream
                .invoke_tagged(10, move |r| r.create_sampled_texture(info))
        };
        ThreadedTexture::with_stream(Arc::new(backend), Arc::clone(&self.stream), width, height)
    }

    fn create_texture_with_caps(
        &self,
        info: TextureCreateInfo,
        is_sampled: bool,
        caps: TextureHostCaps,
    ) -> Self::Texture {
        let (width, height) = (info.width, info.height);
        let backend = if let Some(ref direct) = self.direct_resources {
            (direct.create_texture_with_caps)(info, is_sampled, caps)
        } else {
            self.stream.invoke_tagged(10, move |r| {
                r.create_texture_with_caps(info, is_sampled, caps)
            })
        };
        ThreadedTexture::with_stream(Arc::new(backend), Arc::clone(&self.stream), width, height)
    }

    fn create_texture_sparse(&self, info: TextureCreateInfo) -> Self::Texture {
        let (width, height) = (info.width, info.height);
        let backend = if let Some(ref direct) = self.direct_resources {
            (direct.create_texture_sparse)(info)
        } else {
            self.stream
                .invoke_tagged(10, move |r| r.create_texture_sparse(info))
        };
        ThreadedTexture::with_stream(Arc::new(backend), Arc::clone(&self.stream), width, height)
    }

    fn create_sampler(&self, info: SamplerCreateInfo) -> Self::Sampler {
        let backend = if let Some(ref direct) = self.direct_resources {
            (direct.create_sampler)(info)
        } else {
            self.stream
                .invoke_tagged(10, move |r| r.create_sampler(info))
        };
        ThreadedSampler::with_stream(Arc::new(backend), Arc::clone(&self.stream))
    }

    fn create_program(&self, shaders: &[ShaderSource], info: ShaderInfo) -> Self::Program {
        let backend = if let Some(ref direct) = self.direct_resources {
            (direct.create_program)(shaders, info)
        } else {
            let owned = shaders.to_vec();
            self.stream
                .invoke_tagged(10, move |r| r.create_program(&owned, info))
        };
        ThreadedProgram::with_stream(Arc::new(backend), Arc::clone(&self.stream))
    }

    fn create_image_array(&self, size: i32, is_buffer: bool) -> Self::ImageArray {
        let backend = if let Some(ref direct) = self.direct_resources {
            (direct.create_image_array)(size, is_buffer)
        } else {
            self.stream
                .invoke_tagged(10, move |r| r.create_image_array(size, is_buffer))
        };
        ThreadedImageArray::with_stream(Arc::new(backend), Arc::clone(&self.stream))
    }

    fn create_texture_array(&self, size: i32, is_buffer: bool) -> Self::TextureArray {
        let backend = if let Some(ref direct) = self.direct_resources {
            (direct.create_texture_array)(size, is_buffer)
        } else {
            self.stream
                .invoke_tagged(10, move |r| r.create_texture_array(size, is_buffer))
        };
        ThreadedTextureArray::with_stream(Arc::new(backend), Arc::clone(&self.stream))
    }

    fn report_counter(
        &self,
        counter_type: CounterType,
        divisor: f32,
        host_reserved: bool,
    ) -> Self::CounterEvent {
        let (slot, slot_pool) = self.counter_slot_pool.as_ref().map_or_else(
            || (Arc::new(OnceLock::new()), None),
            |pool| {
                let slot = pool.pop().unwrap_or_else(|| Arc::new(OnceLock::new()));
                (slot, Some(Arc::clone(pool)))
            },
        );
        self.stream.push(RenderCmd::ReportCounter {
            slot: Arc::clone(&slot),
            counter_type,
            divisor,
            host_reserved,
            notify_idx: NO_COUNTER_NOTIFY,
        });
        ThreadedCounterEvent::from_slot(slot, Arc::clone(&self.stream), slot_pool)
    }

    fn report_counter_arc(
        &self,
        counter_type: CounterType,
        divisor: f32,
        host_reserved: bool,
    ) -> ReportedCounter {
        self.report_counter_arc_with_notify(counter_type, divisor, host_reserved, 0, None)
    }

    fn report_counter_arc_with_notify(
        &self,
        counter_type: CounterType,
        divisor: f32,
        host_reserved: bool,
        tag: u64,
        notifier: Option<&Arc<ImmediateCounterQueue>>,
    ) -> ReportedCounter {
        let ev = self.counter_event_pool.as_ref().map_or_else(
            || {
                let slot = Arc::new(OnceLock::new());
                Arc::new(ThreadedCounterEvent::from_slot(
                    slot,
                    Arc::clone(&self.stream),
                    None,
                ))
            },
            |event_pool| {
                pop_tls_counter_event::<R>(event_pool)
                    .or_else(|| event_pool.pop())
                    .unwrap_or_else(|| {
                        let slot = self
                            .counter_slot_pool
                            .as_ref()
                            .and_then(|pool| pool.pop())
                            .unwrap_or_else(|| Arc::new(OnceLock::new()));
                        Arc::new(ThreadedCounterEvent::from_slot_pooled(
                            slot,
                            Arc::clone(&self.stream),
                            self.counter_slot_pool.as_ref().map(Arc::clone),
                            Arc::downgrade(event_pool),
                        ))
                    })
            },
        );
        match notifier {
            Some(target) => {
                let slot = Arc::clone(ev.slot());
                self.stream.with_batch(|batch| {
                    let notify_idx = batch.push_counter_notify(tag, target);
                    batch.cmds.push(RenderCmd::ReportCounter {
                        slot,
                        counter_type,
                        divisor,
                        host_reserved,
                        notify_idx,
                    });
                });
            }
            None => {
                self.stream.push(RenderCmd::ReportCounter {
                    slot: Arc::clone(ev.slot()),
                    counter_type,
                    divisor,
                    host_reserved,
                    notify_idx: NO_COUNTER_NOTIFY,
                });
            }
        }
        ReportedCounter::Pending(ev)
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
            self.stream.invoke_tagged(10, move |r| {
                r.load_program_binary(&owned, has_fragment_shader, info)
            })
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
            || self.stream.invoke_tagged(11, |r| r.get_current_sync()),
            |hooks| (hooks.get_current_sync)(),
        )
    }

    fn get_cleanup_sync(&self) -> u64 {
        self.hooks.as_ref().map_or_else(
            || self.stream.invoke(|r| r.get_cleanup_sync()),
            |hooks| (hooks.get_cleanup_sync)(),
        )
    }

    fn get_buffer_device_address(&self, buffer: BufferHandle) -> u64 {
        if let Some(ref hooks) = self.hooks {
            if let Some(addr) = (hooks.get_buffer_device_address)(buffer) {
                return addr;
            }
        }
        self.stream
            .invoke_tagged(4, move |r| r.get_buffer_device_address(buffer))
    }

    fn get_stream_buffer_mapped_ptr(&self, buffer: BufferHandle) -> Option<(usize, usize, bool)> {
        if let Some(ref hooks) = self.hooks {
            return (hooks.get_stream_buffer_mapped_ptr)(buffer);
        }
        self.stream
            .invoke_tagged(7, move |r| r.get_stream_buffer_mapped_ptr(buffer))
    }

    fn create_buffer_from_host_memory(&self, host_ptr: usize, size: i32) -> BufferHandle {
        if let Some(ref direct) = self.direct_resources {
            return (direct.create_buffer_from_host_memory)(host_ptr, size);
        }
        self.stream.invoke_tagged(10, move |r| {
            r.create_buffer_from_host_memory(host_ptr, size)
        })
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
            self.stream.invoke_tagged(11, |r| r.flush_caches());
        }
    }

    fn flush_commands(&self) {
        self.stream.flush();
    }

    fn dump_diag_stats(&self) {
        dump_wait_sync_diag_stats();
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

    fn vram_suballocator_free_bytes(&self) -> u64 {
        self.hooks
            .as_ref()
            .map_or(0, |h| (h.vram_suballocator_free_bytes)())
    }

    fn is_foreground_pso_compiling(&self) -> bool {
        self.hooks
            .as_ref()
            .is_some_and(|h| (h.is_foreground_pso_compiling)())
    }

    fn snapshot_buffer_for_readback(
        &self,
        handle: BufferHandle,
        offset: usize,
        size: usize,
        sync_id: u64,
        on_retire: Box<dyn FnOnce(&[u8]) + Send>,
    ) -> bool {
        if !self.stream.direct_reads_safe() || self.stream.thread().is_closed() {
            return false;
        }
        // Whether the backend takes it is only known on the render thread. If it does
        // not, `on_retire` is dropped without being called.
        self.stream.push(RenderCmd::SnapshotBufferForReadback {
            handle,
            offset,
            size,
            sync_id,
            on_retire,
        });
        true
    }

    fn begin_shutdown(&self) {
        if self.shutting_down.swap(true, Ordering::AcqRel) {
            return;
        }
        self.stream.begin_shutdown();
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

    fn has_ready_counters(&self) -> bool {
        self.hooks.as_ref().is_none_or(|h| (h.has_ready_counters)())
    }

    fn resolved_counter_generation(&self) -> u64 {
        self.hooks.as_ref().map_or(u64::MAX, |h| {
            let backend_gen = (h.resolved_counter_generation)();
            if backend_gen == u64::MAX {
                u64::MAX
            } else {
                let combined = backend_gen.wrapping_add(self.stream.immediate_counter_generation());
                if combined == u64::MAX { 0 } else { combined }
            }
        })
    }

    fn immediate_counter_generation(&self) -> u64 {
        if self.hooks.is_some() {
            let imm = self.stream.immediate_counter_generation();
            if imm == u64::MAX { 0 } else { imm }
        } else {
            u64::MAX
        }
    }

    fn update_counters(&self) {
        let should_push = self
            .hooks
            .as_ref()
            .is_none_or(|h| (h.try_claim_counter_update)());
        if !should_push {
            return;
        }
        self.stream.push(RenderCmd::UpdateCounters);
    }

    fn pre_frame(&self) {
        self.stream.push(RenderCmd::PreFrame);
    }

    fn reset_counter(&self, counter_type: CounterType) {
        self.stream.push(RenderCmd::ResetCounter(counter_type));
    }

    fn wait_sync(&self, id: u64) {
        let _core_lend_guard = GuestSyncCoreLendGuard::enter();
        if let Some(ref hooks) = self.hooks {
            // Advertise this blocked guest thread BEFORE `wait_sync_created`
            // drains `BatchStream`, so `gal-render` stops deferring outside-pass
            // strict syncs and readbacks while we wait.
            let _wait_guard = GuestSyncWaitGuard::new(hooks.note_guest_sync_waiter.as_ref());
            let diag = wait_sync_diag_enabled();
            let t0 = diag.then(std::time::Instant::now);
            // Wait only for `create_sync(id)` to execute on the render thread,
            // then wait on the GPU timeline semaphore on the calling thread so
            // the render thread keeps recording subsequent draws uninterrupted.
            self.stream.wait_sync_created(id);
            let t1 = diag.then(std::time::Instant::now);
            (hooks.wait_sync)(id);
            if let (Some(t0), Some(t1)) = (t0, t1) {
                let created_ns =
                    u64::try_from(t1.saturating_duration_since(t0).as_nanos()).unwrap_or(u64::MAX);
                let gpu_ns = u64::try_from(t1.elapsed().as_nanos()).unwrap_or(u64::MAX);
                WAIT_SYNC_CALLS.fetch_add(1, Ordering::Relaxed);
                WAIT_SYNC_CREATED_NS.fetch_add(created_ns, Ordering::Relaxed);
                WAIT_SYNC_GPU_NS.fetch_add(gpu_ns, Ordering::Relaxed);
            }
        } else {
            self.stream.invoke_tagged(11, move |r| r.wait_sync(id));
        }
    }

    fn note_guest_sync_waiter(&self, delta: i32) {
        if let Some(ref hooks) = self.hooks {
            (hooks.note_guest_sync_waiter)(delta);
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
        self.stream
            .invoke_tagged(10, move |r| r.create_buffer(size, access))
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
        self.stream.invoke_tagged(10, move |r| {
            let handle = r.create_buffer(size, BufferAccess::DEFAULT);
            if !data.is_empty() {
                r.set_buffer_data(handle, 0, &data);
            }
            handle
        })
    }

    fn create_buffer_sparse(&self, storage_buffers: &[BufferRange]) -> BufferHandle {
        let owned = storage_buffers.to_vec();
        self.stream
            .invoke_tagged(5, move |r| r.create_buffer_sparse(&owned))
    }

    fn delete_buffer(&self, buffer: BufferHandle) {
        self.stream.push(RenderCmd::DeleteBuffer(buffer));
    }

    fn get_buffer_data(&self, buffer: BufferHandle, offset: i32, size: i32) -> Vec<u8> {
        self.stream
            .invoke_tagged(6, move |r| r.get_buffer_data(buffer, offset, size))
    }

    fn get_buffer_data_synced(&self, buffer: BufferHandle, offset: i32, size: i32) -> Vec<u8> {
        if let Some(ref hooks) = self.hooks {
            (hooks.get_buffer_data_synced)(buffer, offset, size)
        } else {
            self.stream
                .invoke_tagged(6, move |r| r.get_buffer_data_synced(buffer, offset, size))
        }
    }

    fn try_get_retired_buffer_data(
        &self,
        buffer: BufferHandle,
        offset: i32,
        size: i32,
    ) -> Option<Vec<u8>> {
        self.hooks
            .as_ref()
            .and_then(|h| (h.try_get_retired_buffer_data)(buffer, offset, size))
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

    fn set_buffer_data_engine(&self, buffer: BufferHandle, offset: i32, data: &[u8]) {
        self.stream.with_batch(|batch| {
            let bytes = batch.push_bytes(data);
            batch.cmds.push(RenderCmd::SetBufferDataEngine {
                buffer,
                offset,
                bytes,
            });
        });
    }

    fn set_buffer_data_cpu_sync(&self, buffer: BufferHandle, offset: i32, data: &[u8]) {
        self.stream.with_batch(|batch| {
            let bytes = batch.push_bytes(data);
            batch.cmds.push(RenderCmd::SetBufferDataCpuSync {
                buffer,
                offset,
                bytes,
            });
        });
    }

    fn set_buffer_data_batch_cpu_sync(&self, buffer: BufferHandle, spans: &[(i32, &[u8])]) {
        if spans.is_empty() {
            return;
        }
        self.stream.with_batch(|batch| {
            let span_slice = batch.push_buf_spans(spans);
            batch.cmds.push(RenderCmd::SetBufferDataBatchCpuSync {
                buffer,
                spans: span_slice,
            });
        });
    }

    fn set_buffer_data_batch_cpu_sync_owned(
        &self,
        buffer: BufferHandle,
        bytes: Arc<Vec<u8>>,
        spans: &[(i32, u32, u32)],
    ) {
        if spans.is_empty() {
            return;
        }
        self.stream.with_batch(|batch| {
            let args = batch.push_owned_buf_batch(buffer, bytes, spans);
            batch.cmds.push(RenderCmd::SetBufferDataBatchOwned(args));
        });
    }

    fn set_buffer_data_cpu_sync_with(
        &self,
        buffer: BufferHandle,
        max_spans: usize,
        fill: &mut dyn FnMut(&mut CpuSyncStaging<'_>, &mut [CpuSyncSpan]) -> usize,
    ) {
        if max_spans == 0 {
            return;
        }
        self.stream.with_batch(|batch| {
            batch.push_cpu_sync_with(buffer, max_spans, fill);
        });
    }

    fn set_buffer_data_ubo_inline(&self, buffer: BufferHandle, offset: i32, data: &[u8]) {
        self.stream.with_batch(|batch| {
            let bytes = batch.push_bytes(data);
            batch.cmds.push(RenderCmd::SetBufferDataUboInline {
                buffer,
                offset,
                bytes,
            });
        });
    }

    fn set_buffer_data_ubo_inline_with(
        &self,
        buffer: BufferHandle,
        offset: usize,
        size: usize,
        write_fn: &mut dyn FnMut(&mut [u8]),
    ) {
        if size == 0 {
            return;
        }
        self.stream.with_batch(|batch| {
            batch.push_ubo_inline_with(buffer, offset, size, write_fn);
        });
    }

    fn host_buffers_are_cached(&self) -> bool {
        *self
            .cached_host_buffers_cached
            .get_or_init(|| self.stream.invoke(|r| r.host_buffers_are_cached()))
    }

    fn all_buffers_are_host_visible(&self) -> bool {
        *self
            .cached_all_buffers_host_visible
            .get_or_init(|| self.stream.invoke(|r| r.all_buffers_are_host_visible()))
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

    /// The calls the backend got that tests check the exact order of, each with a
    /// number that identifies it.
    type Trace = Arc<Mutex<Vec<(&'static str, u64)>>>;

    /// A backend whose every resource, window, and pipeline is this type. Draws stop
    /// having an effect once `skip` is set, as in a real backend.
    struct Stub {
        kind: &'static str,
        log: Log,
        trace: Trace,
        skip: Arc<AtomicBool>,
        immediate_counter: Arc<AtomicU64>,
    }

    impl Stub {
        fn part(&self, kind: &'static str) -> Self {
            Self {
                kind,
                log: Arc::clone(&self.log),
                trace: Arc::clone(&self.trace),
                skip: Arc::clone(&self.skip),
                immediate_counter: Arc::clone(&self.immediate_counter),
            }
        }

        fn trace(&self, call: &'static str, id: impl TryInto<u64>) {
            let id = id.try_into().unwrap_or(u64::MAX);
            self.trace.lock().expect("trace").push((call, id));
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
        fn prewarm_graphics_pipeline(&self, samples: u32) {
            self.trace("prewarm", samples);
        }
        fn prewarm_graphics_pipeline_background(&self, samples: u32) {
            self.trace("background prewarm", samples);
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
        fn flush(&self) {
            self.note("counter flushed");
        }
        fn poll_result(&self) -> Option<u64> {
            let v = self.immediate_counter.load(Ordering::Acquire);
            (v != u64::MAX).then_some(v)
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
        fn present(&self, _: &Self::Texture, crop: ImageCrop, _: Box<dyn FnOnce() + Send>) {
            self.trace("present", crop.left);
        }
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
        fn draw(&self, _: i32, _: i32, first_vertex: i32, _: i32) {
            self.render();
            self.trace("draw", first_vertex);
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
            binding: i32,
            texture: &Self::Texture,
            sampler: Option<&Self::Sampler>,
        ) {
            assert_eq!(texture.kind, "texture");
            let call = sampler.map_or("bind without sampler", |sampler| {
                assert_eq!(sampler.kind, "sampler");
                "bind"
            });
            self.trace(call, binding);
        }
        fn set_textures_and_samplers(
            &self,
            stage: ShaderStage,
            binds: &[(i32, &Self::Texture, Option<&Self::Sampler>)],
        ) {
            self.trace("batch of binds", binds.len() as u64);
            for &(binding, texture, sampler) in binds {
                self.set_texture_and_sampler(stage, binding, texture, sampler);
            }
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
        fn publish_buffer_writes(&self) {
            self.trace("publish", 0);
        }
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
        fn create_sampled_texture(&self, _: TextureCreateInfo) -> Self::Texture {
            self.part("sampled texture")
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
        fn delete_buffer(&self, buffer: BufferHandle) {
            self.note("buffer freed");
            self.trace("delete", buffer.as_raw());
        }
        fn get_buffer_data(&self, _: BufferHandle, _: i32, _: i32) -> Vec<u8> {
            Vec::new()
        }
        fn set_buffer_data(&self, _: BufferHandle, _: i32, data: &[u8]) {
            self.trace("write", u64::from(data[0]));
        }
        fn set_buffer_data_engine(&self, _: BufferHandle, _: i32, data: &[u8]) {
            self.trace("engine write", u64::from(data[0]));
        }
        fn set_buffer_data_cpu_sync(&self, _: BufferHandle, _: i32, data: &[u8]) {
            self.trace("cpu write", u64::from(data[0]));
        }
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
        fn create_sync(&self, id: u64, strict: bool) {
            self.note(if strict { "strict sync" } else { "sync" });
            self.trace("sync", id);
        }
        fn snapshot_buffer_for_readback(
            &self,
            handle: BufferHandle,
            offset: usize,
            size: usize,
            sync_id: u64,
            on_retire: Box<dyn FnOnce(&[u8]) + Send>,
        ) -> bool {
            assert_eq!((handle, offset), (BufferHandle::from_raw(7), 0x40));
            self.trace("snapshot", sync_id);
            on_retire(&vec![0xAB; size]);
            true
        }
        fn wait_sync(&self, _: u64) {}
        fn update_counters(&self) {
            self.trace("update_counters", 0);
        }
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
            trace: Trace::default(),
            skip: Arc::new(AtomicBool::new(false)),
            immediate_counter: Arc::new(AtomicU64::new(u64::MAX)),
        }
    }

    fn noting(log: &Log, event: &'static str) -> Arc<dyn Fn() + Send + Sync> {
        let log = Arc::clone(log);
        Arc::new(move || log.lock().expect("log").push(event))
    }

    /// A renderer with hooks that write to `log`, like the Vulkan backend's.
    fn hooked(log: &Log) -> ThreadedRenderer<Stub> {
        traced(log).0
    }

    /// Like [`hooked`], along with the calls the backend gets.
    fn traced(log: &Log) -> (ThreadedRenderer<Stub>, Trace) {
        let backend = stub(log);
        let trace = Arc::clone(&backend.trace);
        let skip = Arc::clone(&backend.skip);
        let begun = noting(log, "shutdown begun");
        let hooks = DirectBackendHooks {
            wait_sync: Arc::new(|_| {}),
            note_guest_sync_waiter: Arc::new(|_| {}),
            get_current_sync: Arc::new(|| 0),
            get_cleanup_sync: Arc::new(|| 0),
            background_action: Arc::new(|action, _| action()),
            get_buffer_data_synced: Arc::new(|_, _, _| Vec::new()),
            try_get_retired_buffer_data: Arc::new(|_, _, _| None),
            get_buffer_device_address: Arc::new(|_| Some(0)),
            get_stream_buffer_mapped_ptr: Arc::new(|_| None),
            vram_usage_mib: Arc::new(|| (0, 0)),
            vram_spill_bytes: Arc::new(|| 0),
            vram_suballocator_free_bytes: Arc::new(|| 4096),
            is_foreground_pso_compiling: Arc::new(|| false),
            has_ready_counters: Arc::new(|| true),
            try_claim_counter_update: Arc::new(|| true),
            resolved_counter_generation: Arc::new(|| u64::MAX),
            flush_caches: noting(log, "cache save started"),
            begin_shutdown: Arc::new(move || {
                skip.store(true, Ordering::Release);
                begun();
            }),
            finish_caches: noting(log, "caches saved"),
        };
        let renderer = ThreadedRenderer::from_existing_with_hooks(backend, Some(hooks));
        (renderer, trace)
    }

    fn texture_info() -> TextureCreateInfo {
        TextureCreateInfo {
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
        }
    }

    fn present(renderer: &ThreadedRenderer<Stub>, texture: &ThreadedTexture<Stub>, id: i32) {
        let crop = ImageCrop {
            left: id,
            right: 0,
            top: 0,
            bottom: 0,
            flip_x: false,
            flip_y: false,
            is_stretched: false,
            aspect_ratio_x: 1.0,
            aspect_ratio_y: 1.0,
        };
        renderer.window().present(texture, crop, Box::new(|| {}));
    }

    /// Everything the backend got so far, including what is still in the batch.
    fn calls(renderer: &ThreadedRenderer<Stub>, trace: &Trace) -> Vec<(&'static str, u64)> {
        let _ = renderer.program_count();
        std::mem::take(&mut *trace.lock().expect("trace"))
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
        let texture = renderer.create_texture(texture_info());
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
    fn only_strict_syncs_flush_the_batch() {
        let log = Log::default();
        let renderer = hooked(&log);
        // What the render thread got to see so far. This does not flush the batch.
        let shipped = || {
            renderer.thread().invoke(|_| {});
            events(&log)
        };

        renderer.pipeline().draw(3, 1, 0, 0);
        renderer.create_sync(1, false);
        renderer.pipeline().draw(3, 1, 0, 0);
        assert_eq!(shipped(), [] as [&str; 0]);
        renderer.create_sync(2, true);
        assert_eq!(shipped(), ["draw", "sync", "draw", "strict sync"]);

        // Waiting for one flushes it.
        renderer.create_sync(3, false);
        assert_eq!(shipped().len(), 4);
        renderer.wait_sync(3);
        assert_eq!(events(&log).len(), 5);

        // Unless that has happened already.
        renderer.pipeline().draw(3, 1, 0, 0);
        renderer.wait_sync(3);
        renderer.wait_sync(2);
        assert_eq!(shipped().len(), 5);
        renderer.flush_commands();
        assert_eq!(shipped().len(), 6);

        // They still count toward the size limit of the batch.
        for id in 4..2000 {
            renderer.create_sync(id, false);
        }
        assert!(shipped().len() > 1000);
    }

    #[test]
    fn waiting_for_a_sync_that_is_just_being_queued_does_not_hang() {
        const ROUNDS: u64 = 5000;
        let log = Log::default();
        let renderer = hooked(&log);
        let start = std::sync::Barrier::new(2);
        std::thread::scope(|scope| {
            scope.spawn(|| {
                for id in 1..=ROUNDS {
                    start.wait();
                    renderer.create_sync(id, false);
                }
            });
            // Nothing else flushes the batch.
            for id in 1..=ROUNDS {
                start.wait();
                renderer.wait_sync(id);
            }
        });
    }

    #[test]
    fn flushing_a_known_counter_does_not_wait_for_the_render_thread() {
        let log = Log::default();
        let renderer = hooked(&log);
        let counter = renderer.report_counter(CounterType::SamplesPassed, 1.0, false);
        // A synchronous call runs everything queued, including the counter report.
        let _ = renderer.program_count();

        let release = block(&renderer);
        // This would deadlock here if it waited for the render thread.
        counter.flush();
        assert_eq!(events(&log), ["counter flushed"]);
        release.send(()).expect("render thread waiting");

        // One that was not created yet has to wait for that.
        let pending = renderer.report_counter(CounterType::SamplesPassed, 1.0, false);
        pending.flush();
        assert_eq!(events(&log), ["counter flushed", "counter flushed"]);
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

    #[test]
    fn sampled_textures_are_told_apart_with_and_without_direct_hooks() {
        let log = Log::default();
        let renderer = ThreadedRenderer::from_existing(stub(&log));
        let texture = renderer.create_texture(texture_info());
        assert_eq!(texture.inner().kind, "texture");
        let sampled = renderer.create_sampled_texture(texture_info());
        assert_eq!(sampled.inner().kind, "sampled texture");
        let caps = TextureHostCaps {
            force_storage_usage: true,
            force_unrestricted_mutable: false,
            prefer_system_memory: false,
        };
        let forced = renderer.create_texture_with_caps(texture_info(), true, caps);
        assert_eq!(forced.inner().kind, "sampled texture");
        let forced = renderer.create_texture_with_caps(texture_info(), false, caps);
        assert_eq!(forced.inner().kind, "texture");

        let make = |kind| {
            let backend = stub(&log);
            Arc::new(move |_| backend.part(kind))
        };
        let backend = stub(&log);
        let direct = DirectResourceHooks {
            create_texture: make("direct texture"),
            create_sampled_texture: make("direct sampled texture"),
            create_texture_with_caps: Arc::new(move |_, is_sampled, given| {
                assert!(is_sampled);
                assert_eq!(given, caps);
                backend.part("direct texture with caps")
            }),
            create_texture_sparse: make("direct sparse texture"),
            create_sampler: Arc::new(|_| unreachable!()),
            create_program: Arc::new(|_, _| unreachable!()),
            load_program_binary: Arc::new(|_, _, _| unreachable!()),
            create_image_array: Arc::new(|_, _| unreachable!()),
            create_texture_array: Arc::new(|_, _| unreachable!()),
            create_buffer: Arc::new(|_, _| unreachable!()),
            create_buffer_from_host_memory: Arc::new(|_, _| unreachable!()),
        };
        let renderer = ThreadedRenderer::from_existing_with_direct(stub(&log), None, Some(direct));
        let sampled = renderer.create_sampled_texture(texture_info());
        assert_eq!(sampled.inner().kind, "direct sampled texture");
        let forced = renderer.create_texture_with_caps(texture_info(), true, caps);
        assert_eq!(forced.inner().kind, "direct texture with caps");
        let texture = renderer.create_texture(texture_info());
        assert_eq!(texture.inner().kind, "direct texture");
    }

    #[test]
    fn free_vram_is_queried_without_the_render_thread() {
        let log = Log::default();
        let renderer = hooked(&log);
        let release = block(&renderer);
        assert_eq!(renderer.vram_suballocator_free_bytes(), 4096);
        release.send(()).expect("render thread waiting");

        let renderer = ThreadedRenderer::from_existing(stub(&log));
        assert_eq!(renderer.vram_suballocator_free_bytes(), 0, "unknown");
    }

    #[test]
    fn calls_of_all_kinds_from_all_threads_keep_their_order() {
        let log = Log::default();
        let (renderer, trace) = traced(&log);
        let texture = renderer.create_texture(texture_info());
        let mut expected = Vec::new();
        let (to_other, turns) = channel::<u64>();
        let (done, other_done) = channel::<()>();
        std::thread::scope(|scope| {
            let (renderer, texture) = (&renderer, &texture);
            scope.spawn(move || {
                for turn in turns {
                    match turn % 6 {
                        0 => renderer.delete_buffer(BufferHandle::from_raw(turn)),
                        1 => renderer.create_sync(turn, false),
                        2 => renderer.create_sync(turn, true),
                        3 => present(renderer, texture, i32::try_from(turn).expect("id")),
                        4 => renderer.flush_commands(),
                        _ => {
                            let _ = renderer.program_count();
                        }
                    }
                    done.send(()).expect("main thread waiting");
                }
            });

            let mut vertex = 0;
            for turn in 0..600u64 {
                // Enough at times to become the producer, or to fill the batch.
                let draws = match turn % 5 {
                    0 => 1,
                    1 => 100,
                    2 => 3,
                    3 => 700,
                    _ => 65,
                };
                for _ in 0..draws {
                    renderer.pipeline().draw(3, 1, vertex, 0);
                    expected.push(("draw", u64::try_from(vertex).expect("id")));
                    vertex += 1;
                }
                // The other thread goes after these draws, which it must not overtake.
                to_other.send(turn).expect("other thread waiting");
                other_done.recv().expect("other thread");
                match turn % 6 {
                    0 => expected.push(("delete", turn)),
                    1 | 2 => expected.push(("sync", turn)),
                    3 => expected.push(("present", turn)),
                    _ => {}
                }
            }
            drop(to_other);
        });
        assert!(calls(&renderer, &trace) == expected, "calls out of order");
    }

    #[test]
    fn buffer_writes_keep_their_kind_and_their_order_to_publishes() {
        let log = Log::default();
        let (renderer, trace) = traced(&log);
        let buffer = BufferHandle::from_raw(7);
        renderer.set_buffer_data(buffer, 0, &[1]);
        renderer.set_buffer_data_engine(buffer, 0, &[2]);
        renderer.pipeline().draw(3, 1, 0, 0);
        renderer.set_buffer_data_cpu_sync(buffer, 0, &[3]);
        renderer.pipeline().publish_buffer_writes();
        renderer.pipeline().draw(3, 1, 1, 0);
        assert_eq!(
            calls(&renderer, &trace),
            [
                ("write", 1),
                ("engine write", 2),
                ("draw", 0),
                ("cpu write", 3),
                ("publish", 0),
                ("draw", 1),
            ]
        );
    }

    #[test]
    fn unsynchronized_threads_each_keep_their_own_order() {
        const DRAWS: i32 = 60_000;
        const DELETES: u64 = 2_000;
        let log = Log::default();
        let (renderer, trace) = traced(&log);
        std::thread::scope(|scope| {
            scope.spawn(|| {
                for vertex in 0..DRAWS {
                    renderer.pipeline().draw(3, 1, vertex, 0);
                }
            });
            scope.spawn(|| {
                for id in 1..=DELETES {
                    renderer.create_sync(id, id % 7 == 0);
                    renderer.wait_sync(id);
                }
            });
            scope.spawn(|| {
                for id in 0..DELETES {
                    renderer.delete_buffer(BufferHandle::from_raw(id));
                    std::thread::yield_now();
                }
            });
        });
        let calls = calls(&renderer, &trace);
        let of = |kind| {
            let ids = calls.iter().filter(move |call| call.0 == kind);
            ids.map(|call| call.1).collect::<Vec<_>>()
        };
        let draws = 0..u64::try_from(DRAWS).expect("id");
        assert!(of("draw").into_iter().eq(draws), "draws out of order");
        assert_eq!(of("sync"), (1..=DELETES).collect::<Vec<_>>());
        assert_eq!(of("delete"), (0..DELETES).collect::<Vec<_>>());
    }

    #[test]
    fn dropping_the_renderer_runs_what_a_live_producer_left_in_the_batch() {
        let log = Log::default();
        let (renderer, trace) = traced(&log);
        let stream = Arc::downgrade(&renderer.stream);
        let mut total = 300usize;
        for vertex in 0..300 {
            renderer.pipeline().draw(3, 1, vertex, 0);
        }
        if trace.lock().expect("trace").len() == total {
            renderer.pipeline().draw(3, 1, 300, 0);
            total += 1;
        }
        assert!(
            trace.lock().expect("trace").len() < total,
            "still in the batch"
        );
        // This thread is the producer and lives on, but another one drops it.
        std::thread::spawn(move || drop(renderer))
            .join()
            .expect("dropped");
        assert_eq!(trace.lock().expect("trace").len(), total);
        assert!(stream.upgrade().is_none(), "something keeps the stream");
        assert_eq!(Arc::strong_count(&trace), 1, "something keeps the backend");
    }

    #[test]
    fn batched_binds_run_in_order_as_one_command() {
        let log = Log::default();
        let (renderer, trace) = traced(&log);
        let texture = renderer.create_texture(texture_info());
        let sampler = renderer.create_sampler(SamplerCreateInfo::create(
            MinFilter::Linear,
            MagFilter::Linear,
        ));
        let binds = |bindings: std::ops::Range<i32>| {
            bindings
                .map(|n| (n, &texture, (n % 2 == 0).then_some(&sampler)))
                .collect::<Vec<_>>()
        };
        let bound = |bindings: std::ops::Range<u64>| {
            bindings.map(|n| {
                let even = n % 2 == 0;
                (if even { "bind" } else { "bind without sampler" }, n)
            })
        };

        let pipeline = renderer.pipeline();
        pipeline.draw(3, 1, 1, 0);
        pipeline.set_textures_and_samplers(ShaderStage::Fragment, &binds(0..5));
        pipeline.set_textures_and_samplers(ShaderStage::Fragment, &[]);
        pipeline.set_texture_and_sampler(ShaderStage::Fragment, 9, &texture, None);
        pipeline.set_textures_and_samplers(ShaderStage::Fragment, &binds(5..6));
        pipeline.draw(3, 1, 2, 0);
        renderer.stream.with_batch(|batch| {
            assert_eq!(batch.cmds.len(), 5);
            assert_eq!(batch.texture_binds.len(), 6);
        });
        let mut expected = vec![("draw", 1), ("batch of binds", 5)];
        expected.extend(bound(0..5));
        expected.extend([("bind without sampler", 9), ("batch of binds", 1)]);
        expected.extend(bound(5..6));
        expected.push(("draw", 2));
        assert_eq!(calls(&renderer, &trace), expected);

        // Too many for one call to the backend.
        pipeline.set_textures_and_samplers(ShaderStage::Fragment, &binds(0..70));
        let mut expected = Vec::new();
        for bindings in [0..32, 32..64, 64..70] {
            expected.push(("batch of binds", bindings.end - bindings.start));
            expected.extend(bound(bindings));
        }
        assert_eq!(calls(&renderer, &trace), expected);
    }

    #[test]
    fn a_snapshot_runs_before_the_sync_it_belongs_to() {
        let log = Log::default();
        let (renderer, trace) = traced(&log);
        let handle = BufferHandle::from_raw(7);
        let (retired, snapshots) = channel();
        let snapshot = |renderer: &ThreadedRenderer<Stub>, sync_id| {
            let retired = retired.clone();
            let on_retire = Box::new(move |data: &[u8]| {
                retired.send((sync_id, data.to_vec())).expect("receiver");
            });
            renderer.snapshot_buffer_for_readback(handle, 0x40, 3, sync_id, on_retire)
        };

        renderer.pipeline().draw(3, 1, 1, 0);
        assert!(snapshot(&renderer, 5));
        renderer.create_sync(5, true);
        assert!(snapshot(&renderer, 6));
        renderer.create_sync(6, false);
        renderer.wait_sync(6);
        assert_eq!(
            calls(&renderer, &trace),
            [
                ("draw", 1),
                ("snapshot", 5),
                ("sync", 5),
                ("snapshot", 6),
                ("sync", 6)
            ]
        );
        let bytes = vec![0xAB; 3];
        assert_eq!(
            snapshots.try_iter().collect::<Vec<_>>(),
            [(5, bytes.clone()), (6, bytes)]
        );

        // Not queued if it cannot run, or without the hooks to make use of it.
        renderer.shutdown();
        assert!(!snapshot(&renderer, 7));
        let plain = ThreadedRenderer::from_existing(stub(&log));
        assert!(!snapshot(&plain, 7));
        assert_eq!(snapshots.try_iter().count(), 0);
    }

    #[test]
    fn graphics_prewarming_is_forwarded_if_it_can_run_off_the_render_thread() {
        let info = || ShaderInfo {
            fragment_output_map: 0,
            resource_layout: ResourceLayout {
                sets: Vec::new(),
                set_usages: Vec::new(),
            },
            pipeline_state: None,
            from_cache: false,
            uses_hmma: false,
        };
        let log = Log::default();
        let (renderer, trace) = traced(&log);
        let program = renderer.create_program(&[], info());
        // The render thread is stuck, so this would hang if it waited for it.
        let release = block(&renderer);
        program.prewarm_graphics_pipeline(4);
        program.prewarm_graphics_pipeline_background(2);
        assert_eq!(
            *trace.lock().expect("trace"),
            [("prewarm", 4), ("background prewarm", 2)]
        );
        drop(release);

        let backend = stub(&log);
        let trace = Arc::clone(&backend.trace);
        let plain = ThreadedRenderer::from_existing(backend);
        let program = plain.create_program(&[], info());
        program.prewarm_graphics_pipeline(4);
        program.prewarm_graphics_pipeline_background(2);
        assert_eq!(calls(&plain, &trace).len(), 0);
    }

    #[test]
    fn update_counters_short_circuits_and_deduplicates_when_not_claimed() {
        let log = Log::default();
        let backend = stub(&log);
        let trace = Arc::clone(&backend.trace);
        let ready = Arc::new(AtomicBool::new(false));
        let claim = Arc::new(AtomicBool::new(false));
        let resolved_gen = Arc::new(std::sync::atomic::AtomicU64::new(7));
        let ready_hook = Arc::clone(&ready);
        let claim_hook = Arc::clone(&claim);
        let gen_hook = Arc::clone(&resolved_gen);
        let hooks = DirectBackendHooks {
            wait_sync: Arc::new(|_| {}),
            note_guest_sync_waiter: Arc::new(|_| {}),
            get_current_sync: Arc::new(|| 0),
            get_cleanup_sync: Arc::new(|| 0),
            background_action: Arc::new(|action, _| action()),
            get_buffer_data_synced: Arc::new(|_, _, _| Vec::new()),
            try_get_retired_buffer_data: Arc::new(|_, _, _| None),
            get_buffer_device_address: Arc::new(|_| Some(0)),
            get_stream_buffer_mapped_ptr: Arc::new(|_| None),
            vram_usage_mib: Arc::new(|| (0, 0)),
            vram_spill_bytes: Arc::new(|| 0),
            vram_suballocator_free_bytes: Arc::new(|| 4096),
            is_foreground_pso_compiling: Arc::new(|| false),
            has_ready_counters: Arc::new(move || ready_hook.load(Ordering::Acquire)),
            try_claim_counter_update: Arc::new(move || claim_hook.swap(false, Ordering::AcqRel)),
            resolved_counter_generation: Arc::new(move || gen_hook.load(Ordering::Acquire)),
            flush_caches: Arc::new(|| {}),
            begin_shutdown: Arc::new(|| {}),
            finish_caches: Arc::new(|| {}),
        };
        let renderer = ThreadedRenderer::from_existing_with_hooks(backend, Some(hooks));

        assert!(!renderer.has_ready_counters());
        assert_eq!(renderer.resolved_counter_generation(), 7);
        for _ in 0..8 {
            renderer.update_counters();
        }
        assert_eq!(calls(&renderer, &trace), []);

        ready.store(true, Ordering::Release);
        claim.store(true, Ordering::Release);
        resolved_gen.store(8, Ordering::Release);
        assert!(renderer.has_ready_counters());
        assert_eq!(renderer.resolved_counter_generation(), 8);
        // Burst of 8 update_counters() calls while only 1 claim is available must
        // enqueue exactly one `RenderCmd::UpdateCounters`.
        for _ in 0..8 {
            renderer.update_counters();
        }
        assert_eq!(calls(&renderer, &trace), [("update_counters", 0)]);
    }

    #[test]
    fn wait_sync_guest_waiter_guard_tracks_wait_and_unwinds_safely() {
        use std::sync::atomic::AtomicI32;

        let log = Log::default();
        let backend = stub(&log);
        let waiters = Arc::new(AtomicI32::new(0));
        let observed_during_wait = Arc::new(AtomicI32::new(0));
        let should_panic = Arc::new(AtomicBool::new(false));

        let waiters_note = Arc::clone(&waiters);
        let waiters_in_wait = Arc::clone(&waiters);
        let observed_in_wait = Arc::clone(&observed_during_wait);
        let panic_in_wait = Arc::clone(&should_panic);

        let hooks = DirectBackendHooks {
            wait_sync: Arc::new(move |_| {
                observed_in_wait.store(waiters_in_wait.load(Ordering::Acquire), Ordering::Release);
                assert!(!panic_in_wait.load(Ordering::Acquire), "simulated panic");
            }),
            note_guest_sync_waiter: Arc::new(move |delta| {
                waiters_note.fetch_add(delta, Ordering::AcqRel);
            }),
            get_current_sync: Arc::new(|| 0),
            get_cleanup_sync: Arc::new(|| 0),
            background_action: Arc::new(|action, _| action()),
            get_buffer_data_synced: Arc::new(|_, _, _| Vec::new()),
            try_get_retired_buffer_data: Arc::new(|_, _, _| None),
            get_buffer_device_address: Arc::new(|_| Some(0)),
            get_stream_buffer_mapped_ptr: Arc::new(|_| None),
            vram_usage_mib: Arc::new(|| (0, 0)),
            vram_spill_bytes: Arc::new(|| 0),
            vram_suballocator_free_bytes: Arc::new(|| 4096),
            is_foreground_pso_compiling: Arc::new(|| false),
            has_ready_counters: Arc::new(|| true),
            try_claim_counter_update: Arc::new(|| true),
            resolved_counter_generation: Arc::new(|| u64::MAX),
            flush_caches: Arc::new(|| {}),
            begin_shutdown: Arc::new(|| {}),
            finish_caches: Arc::new(|| {}),
        };
        let renderer = ThreadedRenderer::from_existing_with_hooks(backend, Some(hooks));

        // Normal wait: counter is 1 throughout `wait_sync_created` + `hooks.wait_sync`
        // and returns to 0 on exit.
        renderer.create_sync(1, true);
        renderer.wait_sync(1);
        assert_eq!(observed_during_wait.load(Ordering::Acquire), 1);
        assert_eq!(waiters.load(Ordering::Acquire), 0);

        // Unwind safety: if `hooks.wait_sync` panics, `Drop` still decrements to 0.
        should_panic.store(true, Ordering::Release);
        renderer.create_sync(2, true);
        let caught = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            renderer.wait_sync(2);
        }));
        assert!(caught.is_err());
        assert_eq!(waiters.load(Ordering::Acquire), 0);
    }

    #[test]
    fn set_buffer_data_batch_cpu_sync_owned_replays_zero_copy_spans() {
        let log = Log::default();
        let (renderer, trace) = traced(&log);
        let bytes = Arc::new(vec![10u8, 20, 30, 40, 50, 60, 70, 80]);
        let spans = [(0i32, 0u32, 2u32), (16, 3, 2), (64, 6, 2)];

        renderer.set_buffer_data_batch_cpu_sync_owned(
            BufferHandle::from_raw(1),
            Arc::clone(&bytes),
            &spans,
        );
        // Empty spans are ignored without queueing a command.
        renderer.set_buffer_data_batch_cpu_sync_owned(
            BufferHandle::from_raw(1),
            Arc::clone(&bytes),
            &[],
        );

        assert_eq!(
            calls(&renderer, &trace),
            [("cpu write", 10), ("cpu write", 40), ("cpu write", 70)]
        );
        assert_eq!(
            Arc::strong_count(&bytes),
            1,
            "CommandBatch::clear must release shared Arc<Vec<u8>> after replay"
        );
    }

    #[test]
    fn direct_reads_safe_recycles_counter_slots_without_extra_allocations() {
        let log = Log::default();
        let (renderer, _trace) = traced(&log);

        let first = renderer.report_counter(CounterType::SamplesPassed, 1.0, false);
        let first_ptr = Arc::as_ptr(first.slot());
        // Drain the render thread so `ReportCounter` populates and releases its clone.
        let _ = renderer.program_count();
        assert!(first.slot().get().is_some());
        drop(first);

        // Next `report_counter` must reuse the exact cleared `AsyncCounterSlot`
        // from the lock-free pool rather than allocating a fresh `Arc<OnceLock<_>>`.
        let second = renderer.report_counter(CounterType::SamplesPassed, 1.0, false);
        assert_eq!(
            Arc::as_ptr(second.slot()),
            first_ptr,
            "counter_slot_pool must recycle cleared AsyncCounterSlot allocations"
        );
        let _ = renderer.program_count();
        assert!(second.slot().get().is_some());
    }

    #[test]
    fn immediate_report_counter_advances_resolved_generation_without_update_counters() {
        let log = Log::default();
        let backend = stub(&log);
        backend.immediate_counter.store(42, Ordering::Release);
        let trace = Arc::clone(&backend.trace);
        let hooks = DirectBackendHooks {
            wait_sync: Arc::new(|_| {}),
            note_guest_sync_waiter: Arc::new(|_| {}),
            get_current_sync: Arc::new(|| 0),
            get_cleanup_sync: Arc::new(|| 0),
            background_action: Arc::new(|action, _| action()),
            get_buffer_data_synced: Arc::new(|_, _, _| Vec::new()),
            try_get_retired_buffer_data: Arc::new(|_, _, _| None),
            get_buffer_device_address: Arc::new(|_| Some(0)),
            get_stream_buffer_mapped_ptr: Arc::new(|_| None),
            vram_usage_mib: Arc::new(|| (0, 0)),
            vram_spill_bytes: Arc::new(|| 0),
            vram_suballocator_free_bytes: Arc::new(|| 4096),
            is_foreground_pso_compiling: Arc::new(|| false),
            has_ready_counters: Arc::new(|| false),
            try_claim_counter_update: Arc::new(|| false),
            resolved_counter_generation: Arc::new(|| 10),
            flush_caches: Arc::new(|| {}),
            begin_shutdown: Arc::new(|| {}),
            finish_caches: Arc::new(|| {}),
        };
        let renderer = ThreadedRenderer::from_existing_with_hooks(backend, Some(hooks));

        assert_eq!(renderer.resolved_counter_generation(), 10);
        let ev1 = renderer.report_counter(CounterType::SamplesPassed, 1.0, false);
        let ev2 = renderer.report_counter(CounterType::SamplesPassed, 1.0, false);
        // Sync with render thread so the batch containing both immediate
        // `ReportCounter` commands finishes executing.
        let _ = renderer.program_count();

        // Both slots are populated and `resolved_counter_generation()` advanced
        // directly on `gal-render` with ZERO `RenderCmd::UpdateCounters` pushed.
        assert_eq!(ev1.poll_result(), Some(42));
        assert_eq!(ev2.poll_result(), Some(42));
        assert!(renderer.resolved_counter_generation() > 10);
        renderer.update_counters();
        assert_eq!(calls(&renderer, &trace), []);
    }

    #[test]
    fn report_counter_arc_recycles_whole_arc_preserves_downcast_and_skips_invalid_cmd() {
        let log = Log::default();
        let (renderer, _trace) = traced(&log);

        let ReportedCounter::Pending(first) =
            renderer.report_counter_arc(CounterType::SamplesPassed, 1.0, false)
        else {
            panic!("ThreadedRenderer::report_counter_arc must return Pending");
        };
        let first_ev = first
            .as_any()
            .and_then(|a| a.downcast_ref::<ThreadedCounterEvent<Stub>>())
            .expect("pooled counter must downcast to ThreadedCounterEvent");
        let first_ptr = std::ptr::from_ref(first_ev);
        let first_slot_ptr = Arc::as_ptr(first_ev.slot());
        // Drain the render thread so `ReportCounter` populates and releases its slot clone.
        let _ = renderer.program_count();
        first.set_invalid(true);
        assert!(first.invalid());
        first.recycle();

        // Next `report_counter_arc` reuses the exact same `Arc<ThreadedCounterEvent>`
        // and `AsyncCounterSlot` with `invalid` reset to `false`.
        let ReportedCounter::Pending(second) =
            renderer.report_counter_arc(CounterType::SamplesPassed, 1.0, false)
        else {
            panic!("expected Pending");
        };
        let second_ev = second
            .as_any()
            .and_then(|a| a.downcast_ref::<ThreadedCounterEvent<Stub>>())
            .expect("downcast");
        assert_eq!(std::ptr::from_ref(second_ev), first_ptr);
        assert_eq!(Arc::as_ptr(second_ev.slot()), first_slot_ptr);
        assert!(!second.invalid());

        let _ = renderer.program_count();
        second.recycle();
        // Verify shutdown + drop releases every pooled handle cleanly (zero Arc cycles).
        let stream_weak = Arc::downgrade(&renderer.stream);
        drop(renderer);
        assert!(
            stream_weak.upgrade().is_none(),
            "dropping ThreadedRenderer must not retain pooled Arc<BatchStream> cycles"
        );
    }

    #[test]
    fn guest_sync_wait_hooks_fire_around_wait_sync_and_on_unwind() {
        use std::cell::Cell;

        thread_local! {
            static ENTERED: Cell<usize> = const { Cell::new(0) };
            static EXITED: Cell<usize> = const { Cell::new(0) };
            static ACTIVE: Cell<usize> = const { Cell::new(0) };
        }

        fn on_enter() -> usize {
            let n = ENTERED.with(|c| {
                let next = c.get() + 1;
                c.set(next);
                next
            });
            ACTIVE.with(|c| c.set(c.get() + 1));
            n
        }

        fn on_exit(token: usize) {
            EXITED.with(|c| c.set(token));
            ACTIVE.with(|c| c.set(c.get() - 1));
        }

        ENTERED.with(|c| c.set(0));
        EXITED.with(|c| c.set(0));
        ACTIVE.with(|c| c.set(0));

        let log = Log::default();
        let backend = stub(&log);
        let observed_active = Arc::new(AtomicUsize::new(0));
        let should_panic = Arc::new(AtomicBool::new(false));
        let observed_in_wait = Arc::clone(&observed_active);
        let panic_in_wait = Arc::clone(&should_panic);

        let hooks = DirectBackendHooks {
            wait_sync: Arc::new(move |_| {
                observed_in_wait.store(ACTIVE.with(Cell::get), Ordering::Release);
                assert!(!panic_in_wait.load(Ordering::Acquire), "simulated panic");
            }),
            note_guest_sync_waiter: Arc::new(|_| {}),
            get_current_sync: Arc::new(|| 0),
            get_cleanup_sync: Arc::new(|| 0),
            background_action: Arc::new(|action, _| action()),
            get_buffer_data_synced: Arc::new(|_, _, _| Vec::new()),
            try_get_retired_buffer_data: Arc::new(|_, _, _| None),
            get_buffer_device_address: Arc::new(|_| Some(0)),
            get_stream_buffer_mapped_ptr: Arc::new(|_| None),
            vram_usage_mib: Arc::new(|| (0, 0)),
            vram_spill_bytes: Arc::new(|| 0),
            vram_suballocator_free_bytes: Arc::new(|| 4096),
            is_foreground_pso_compiling: Arc::new(|| false),
            has_ready_counters: Arc::new(|| true),
            try_claim_counter_update: Arc::new(|| true),
            resolved_counter_generation: Arc::new(|| u64::MAX),
            flush_caches: Arc::new(|| {}),
            begin_shutdown: Arc::new(|| {}),
            finish_caches: Arc::new(|| {}),
        };
        let renderer = ThreadedRenderer::from_existing_with_hooks(backend, Some(hooks));

        let prev = set_guest_sync_wait_hooks(Some((on_enter, on_exit)));
        assert!(prev.is_none());

        renderer.create_sync(1, true);
        renderer.wait_sync(1);
        assert_eq!(observed_active.load(Ordering::Acquire), 1);
        assert_eq!(ENTERED.with(Cell::get), 1);
        assert_eq!(EXITED.with(Cell::get), 1);
        assert_eq!(ACTIVE.with(Cell::get), 0);

        should_panic.store(true, Ordering::Release);
        renderer.create_sync(2, true);
        let caught = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            renderer.wait_sync(2);
        }));
        assert!(caught.is_err());
        assert_eq!(ENTERED.with(Cell::get), 2);
        assert_eq!(EXITED.with(Cell::get), 2);
        assert_eq!(ACTIVE.with(Cell::get), 0);

        let cleared = set_guest_sync_wait_hooks(None);
        assert!(cleared.is_some());
    }

    #[test]
    fn set_images_and_ubo_inline_with_roundtrip_and_tls_counter_pool_avoids_queue_cas() {
        let log = Log::default();
        let backend = stub(&log);
        let hooks = DirectBackendHooks {
            wait_sync: Arc::new(|_| {}),
            note_guest_sync_waiter: Arc::new(|_| {}),
            get_current_sync: Arc::new(|| 0),
            get_cleanup_sync: Arc::new(|| 0),
            background_action: Arc::new(|action, _| action()),
            get_buffer_data_synced: Arc::new(|_, _, _| Vec::new()),
            try_get_retired_buffer_data: Arc::new(|_, _, _| None),
            get_buffer_device_address: Arc::new(|_| Some(0)),
            get_stream_buffer_mapped_ptr: Arc::new(|_| None),
            vram_usage_mib: Arc::new(|| (0, 0)),
            vram_spill_bytes: Arc::new(|| 0),
            vram_suballocator_free_bytes: Arc::new(|| 0),
            is_foreground_pso_compiling: Arc::new(|| false),
            has_ready_counters: Arc::new(|| true),
            try_claim_counter_update: Arc::new(|| true),
            resolved_counter_generation: Arc::new(|| u64::MAX),
            flush_caches: Arc::new(|| {}),
            begin_shutdown: Arc::new(|| {}),
            finish_caches: Arc::new(|| {}),
        };
        let renderer = ThreadedRenderer::from_existing_with_hooks(backend, Some(hooks));

        // 1. Batched `set_images` forwards cleanly through `BatchStream` without panicking.
        let t0 = renderer.create_texture(texture_info());
        let t1 = renderer.create_texture(texture_info());
        renderer
            .pipeline()
            .set_images(ShaderStage::Compute, &[(0, &t0), (1, &t1)]);
        // Redundant rebind is deduplicated by producer shadow state.
        renderer
            .pipeline()
            .set_images(ShaderStage::Compute, &[(0, &t0), (1, &t1)]);

        // 2. Zero-copy `set_buffer_data_ubo_inline_with` stages directly into `batch.bytes`.
        let mut wrote = false;
        renderer.set_buffer_data_ubo_inline_with(BufferHandle::from_raw(7), 16, 8, &mut |dst| {
            dst.copy_from_slice(&[1, 2, 3, 4, 5, 6, 7, 8]);
            wrote = true;
        });
        assert!(wrote);

        // 3. Thread-local counter free-list recycles handles without pushing into `counter_event_pool`.
        let first = match renderer.report_counter_arc_with_notify(
            CounterType::SamplesPassed,
            1.0,
            false,
            0,
            None,
        ) {
            ReportedCounter::Pending(ev) => ev,
            ReportedCounter::Ready(_) => panic!("expected pending counter"),
        };
        let first_ptr = Arc::as_ptr(&first).cast::<()>();
        // Flush render thread so `first` holds the sole strong reference to its slot.
        let _ = renderer.program_count();
        first.recycle();
        // Recycled event should reside in TLS rather than hitting the shared ArrayQueue!
        assert!(
            renderer
                .counter_event_pool
                .as_ref()
                .expect("pool")
                .is_empty(),
            "recycled counter event should stay in thread-local cache without ArrayQueue CAS"
        );
        let second = match renderer.report_counter_arc_with_notify(
            CounterType::SamplesPassed,
            1.0,
            false,
            0,
            None,
        ) {
            ReportedCounter::Pending(ev) => ev,
            ReportedCounter::Ready(_) => panic!("expected pending counter"),
        };
        assert_eq!(
            Arc::as_ptr(&second).cast::<()>(),
            first_ptr,
            "second report_counter_arc_with_notify must reuse the TLS-recycled Arc"
        );
        let _ = renderer.program_count();
        second.recycle();

        // Dropping `ThreadedRenderer` clears TLS entries so no `BatchStream` cycle leaks.
        let stream_weak = Arc::downgrade(&renderer.stream);
        drop(t0);
        drop(t1);
        drop(renderer);
        assert!(stream_weak.upgrade().is_none());
    }

    #[test]
    #[allow(clippy::too_many_lines)]
    fn share_pending_isolates_invalidation_shares_result_and_recycles_cleanly() {
        let log = Log::default();
        let backend = stub(&log);
        backend.immediate_counter.store(42, Ordering::Release);
        let hooks = DirectBackendHooks {
            wait_sync: Arc::new(|_| {}),
            note_guest_sync_waiter: Arc::new(|_| {}),
            get_current_sync: Arc::new(|| 0),
            get_cleanup_sync: Arc::new(|| 0),
            background_action: Arc::new(|action, _| action()),
            get_buffer_data_synced: Arc::new(|_, _, _| Vec::new()),
            try_get_retired_buffer_data: Arc::new(|_, _, _| None),
            get_buffer_device_address: Arc::new(|_| Some(0)),
            get_stream_buffer_mapped_ptr: Arc::new(|_| None),
            vram_usage_mib: Arc::new(|| (0, 0)),
            vram_spill_bytes: Arc::new(|| 0),
            vram_suballocator_free_bytes: Arc::new(|| 0),
            is_foreground_pso_compiling: Arc::new(|| false),
            has_ready_counters: Arc::new(|| true),
            try_claim_counter_update: Arc::new(|| true),
            resolved_counter_generation: Arc::new(|| u64::MAX),
            flush_caches: Arc::new(|| {}),
            begin_shutdown: Arc::new(|| {}),
            finish_caches: Arc::new(|| {}),
        };
        let renderer = ThreadedRenderer::from_existing_with_hooks(backend, Some(hooks));

        let ReportedCounter::Pending(ev_a) =
            renderer.report_counter_arc(CounterType::SamplesPassed, 1.0, false)
        else {
            panic!("expected Pending");
        };
        let ev_b = ev_a
            .share_pending()
            .expect("valid pending counter must support share_pending");
        let ev_c = ev_b
            .share_pending()
            .expect("shared sibling must also support share_pending");

        // All three handles downcast to `ThreadedCounterEvent` and share one slot.
        let slot_a = Arc::as_ptr(
            ev_a.as_any()
                .and_then(|a| a.downcast_ref::<ThreadedCounterEvent<Stub>>())
                .expect("downcast a")
                .slot(),
        );
        let slot_b = Arc::as_ptr(
            ev_b.as_any()
                .and_then(|a| a.downcast_ref::<ThreadedCounterEvent<Stub>>())
                .expect("downcast b")
                .slot(),
        );
        let slot_c = Arc::as_ptr(
            ev_c.as_any()
                .and_then(|a| a.downcast_ref::<ThreadedCounterEvent<Stub>>())
                .expect("downcast c")
                .slot(),
        );
        assert_eq!(slot_a, slot_b);
        assert_eq!(slot_b, slot_c);

        // Drain render thread so the shared slot resolves to `42`.
        let _ = renderer.program_count();
        assert_eq!(ev_a.poll_if_valid(), CounterPollState::Ready(42));
        assert_eq!(ev_b.poll_if_valid(), CounterPollState::Ready(42));
        assert_eq!(ev_c.poll_if_valid(), CounterPollState::Ready(42));

        // Invalidating `ev_a` must NOT poison `ev_b` or `ev_c`, and an invalid
        // handle must refuse further `share_pending()`.
        ev_a.set_invalid(true);
        assert!(ev_a.invalid());
        assert_eq!(ev_a.poll_if_valid(), CounterPollState::Invalid);
        assert!(ev_a.share_pending().is_none());
        assert!(!ev_b.invalid());
        assert_eq!(ev_b.poll_if_valid(), CounterPollState::Ready(42));
        assert!(!ev_c.invalid());
        assert_eq!(ev_c.poll_if_valid(), CounterPollState::Ready(42));

        // Invalidating `ev_b` must NOT poison `ev_c`.
        ev_b.set_invalid(true);
        assert_eq!(ev_b.poll_if_valid(), CounterPollState::Invalid);
        assert_eq!(ev_c.poll_if_valid(), CounterPollState::Ready(42));

        // Recycling `ev_a` and `ev_b` while `ev_c` still lives must NOT clear
        // the shared slot out from under `ev_c`.
        ev_a.recycle();
        ev_b.recycle();
        assert_eq!(ev_c.poll_if_valid(), CounterPollState::Ready(42));
        ev_c.recycle();

        // A freshly reported event after recycling must start clean (unshared, valid).
        let ReportedCounter::Pending(ev_next) =
            renderer.report_counter_arc(CounterType::SamplesPassed, 1.0, false)
        else {
            panic!("expected Pending");
        };
        let _ = renderer.program_count();
        assert!(!ev_next.invalid());
        assert_eq!(ev_next.poll_if_valid(), CounterPollState::Ready(42));
        ev_next.recycle();

        let stream_weak = Arc::downgrade(&renderer.stream);
        drop(renderer);
        assert!(stream_weak.upgrade().is_none());
    }

    #[test]
    fn try_get_retired_buffer_data_forwards_via_direct_hooks_without_stalling_stream() {
        let log = Log::default();
        let unhooked = ThreadedRenderer::from_existing(stub(&log));
        assert_eq!(
            unhooked.try_get_retired_buffer_data(BufferHandle::from_raw(7), 16, 4),
            None
        );

        let backend = stub(&log);
        let trace = Arc::clone(&backend.trace);
        let hooks = DirectBackendHooks {
            wait_sync: Arc::new(|_| {}),
            note_guest_sync_waiter: Arc::new(|_| {}),
            get_current_sync: Arc::new(|| 0),
            get_cleanup_sync: Arc::new(|| 0),
            background_action: Arc::new(|action, _| action()),
            get_buffer_data_synced: Arc::new(|_, _, _| Vec::new()),
            try_get_retired_buffer_data: Arc::new(|handle, offset, size| {
                (handle == BufferHandle::from_raw(7) && offset == 16 && size == 4)
                    .then(|| vec![0xDE, 0xAD, 0xBE, 0xEF])
            }),
            get_buffer_device_address: Arc::new(|_| Some(0)),
            get_stream_buffer_mapped_ptr: Arc::new(|_| None),
            vram_usage_mib: Arc::new(|| (0, 0)),
            vram_spill_bytes: Arc::new(|| 0),
            vram_suballocator_free_bytes: Arc::new(|| 0),
            is_foreground_pso_compiling: Arc::new(|| false),
            has_ready_counters: Arc::new(|| true),
            try_claim_counter_update: Arc::new(|| true),
            resolved_counter_generation: Arc::new(|| u64::MAX),
            flush_caches: Arc::new(|| {}),
            begin_shutdown: Arc::new(|| {}),
            finish_caches: Arc::new(|| {}),
        };
        let renderer = ThreadedRenderer::from_existing_with_hooks(backend, Some(hooks));

        assert_eq!(
            renderer.try_get_retired_buffer_data(BufferHandle::from_raw(7), 16, 4),
            Some(vec![0xDE, 0xAD, 0xBE, 0xEF])
        );
        assert_eq!(
            renderer.try_get_retired_buffer_data(BufferHandle::from_raw(7), 0, 4),
            None
        );
        assert_eq!(
            renderer.try_get_retired_buffer_data(BufferHandle::from_raw(9), 16, 4),
            None
        );
        assert!(
            trace.lock().expect("trace").is_empty(),
            "try_get_retired_buffer_data must bypass BatchStream completely"
        );
    }
}
