// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! Core GPU abstraction traits.
//!
//! Corresponds to the C# interfaces `IRenderer`, `IPipeline`, `ITexture`,
//! `IProgram`, `ISampler`, `IWindow`, `ICounterEvent`, `IImageArray`, and
//! `ITextureArray`.

use std::sync::Arc;

use crate::enums::{
    BufferAccess, CompareOp, CounterType, DepthMode, Face, FrontFace, IndexType, LogicalOp, Origin,
    PolygonMode, PolygonModeMask, PrimitiveTopology, ProgramLinkStatus,
};
use crate::types::{
    AdvancedBlendDescriptor, BlendDescriptor, BufferAssignment, BufferHandle, BufferRange,
    Capabilities, ColorF, DepthTestDescriptor, Extents2DF, HardwareInfo, ImageCrop,
    MultisampleDescriptor, ProgramPipelineState, Rectangle, ResourceLayout, SamplerCreateInfo,
    ScreenCaptureImageInfo, StencilTestDescriptor, TextureCreateInfo, TextureHostCaps,
    VertexAttribDescriptor, VertexBufferDescriptor, Viewport,
};

// We re-use the descriptors from enums via the type aliases below to keep
// the trait signatures readable.  The descriptor types live in `types` but
// are re-exported from the crate root.

/// A staged CPU-sync upload span `(dst_offset, rel_src_offset, len)` used
/// with [`CpuSyncStaging`] and [`BackendRenderer::set_buffer_data_cpu_sync_with`].
pub type CpuSyncSpan = (i32, usize, usize);

/// Safe zero-copy staging writer for [`BackendRenderer::set_buffer_data_cpu_sync_with`].
///
/// Lets callers copy candidate upload pages directly into the active command
/// batch's byte arena, reusing the trailing slot across unchanged pages and
/// rolling back cleanly when zero spans are committed.
pub struct CpuSyncStaging<'a> {
    bytes: &'a mut Vec<u8>,
    base: usize,
    committed: usize,
}

impl<'a> CpuSyncStaging<'a> {
    /// Creates a new staging writer appending to `bytes`.
    #[inline]
    #[must_use]
    pub fn new(bytes: &'a mut Vec<u8>) -> Self {
        let base = bytes.len();
        Self {
            bytes,
            base,
            committed: 0,
        }
    }

    /// Returns a mutable slice of `len` bytes immediately after all committed
    /// bytes, reusing already-grown trailing bytes across consecutive unchanged
    /// pages without re-zeroing.
    #[inline]
    pub fn tail_mut(&mut self, len: usize) -> &mut [u8] {
        let start = self.base + self.committed;
        let end = start + len;
        if self.bytes.len() < end {
            self.bytes.resize(end, 0);
        }
        &mut self.bytes[start..end]
    }

    /// Writes and commits `data` at the current tail, returning its byte offset
    /// relative to the start of this staging session.
    ///
    /// When no uncommitted trailing scratch bytes exist past the committed
    /// cursor, appends directly via [`Vec::extend_from_slice`] without
    /// zero-initializing the target range.
    #[inline]
    pub fn write_slice(&mut self, data: &[u8]) -> usize {
        let rel = self.committed;
        let start = self.base + rel;
        let end = start + data.len();
        if self.bytes.len() == start {
            self.bytes.extend_from_slice(data);
        } else if self.bytes.len() <= end {
            self.bytes.truncate(start);
            self.bytes.extend_from_slice(data);
        } else {
            self.bytes[start..end].copy_from_slice(data);
        }
        self.committed += data.len();
        rel
    }

    /// Commits `len` bytes at the current tail (previously populated via
    /// [`Self::tail_mut`]) and returns their byte offset relative to the start
    /// of this staging session.
    #[inline]
    pub const fn commit(&mut self, len: usize) -> usize {
        let rel = self.committed;
        self.committed += len;
        rel
    }

    /// Returns the number of committed bytes in this staging session.
    #[inline]
    #[must_use]
    pub const fn committed_len(&self) -> usize {
        self.committed
    }

    /// Truncates the underlying buffer back to `base + committed`, discarding
    /// any uncommitted trailing scratch bytes, and returns `(base, committed)`.
    #[inline]
    #[must_use]
    pub fn finish(self) -> (usize, usize) {
        self.bytes.truncate(self.base + self.committed);
        (self.base, self.committed)
    }
}

/// Lock-free queue of caller-supplied tags (such as GPU virtual addresses)
/// whose reported counters resolved immediately on the render thread.
///
/// Shared by [`Arc`] between a GPU `CounterCache` and a threaded [`Renderer`]
/// so immediately-resolved counters enqueue their exact keys in `O(1)` without
/// triggering full FIFO tail scans.
#[derive(Debug)]
pub struct ImmediateCounterQueue {
    queue: crossbeam::queue::ArrayQueue<u64>,
    overflow: std::sync::atomic::AtomicBool,
}

impl ImmediateCounterQueue {
    /// Creates a new immediate-counter queue with capacity `cap`.
    #[must_use]
    pub fn new(cap: usize) -> Self {
        Self {
            queue: crossbeam::queue::ArrayQueue::new(cap),
            overflow: std::sync::atomic::AtomicBool::new(false),
        }
    }

    /// Pushes `tag`, latching the overflow flag if the queue is full.
    #[inline]
    pub fn push(&self, tag: u64) {
        if self.queue.push(tag).is_err() {
            self.overflow
                .store(true, std::sync::atomic::Ordering::Release);
        }
    }

    /// Pops the next queued tag, if any.
    #[inline]
    #[must_use]
    pub fn pop(&self) -> Option<u64> {
        self.queue.pop()
    }

    /// Returns `true` when the queue currently holds no tags.
    #[inline]
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.queue.is_empty()
    }

    /// Returns `true` if a previous [`Self::push`] overflowed since the last
    /// [`Self::take_overflow`].
    #[inline]
    #[must_use]
    pub fn has_overflow(&self) -> bool {
        self.overflow.load(std::sync::atomic::Ordering::Acquire)
    }

    /// Atomically reads and clears the overflow flag.
    #[inline]
    #[must_use]
    pub fn take_overflow(&self) -> bool {
        self.overflow
            .swap(false, std::sync::atomic::Ordering::AcqRel)
    }
}

/// Shader source for program creation.
#[derive(Debug, Clone)]
pub struct ShaderSource {
    /// GLSL or HLSL source code (if any).
    pub code: Option<String>,
    /// SPIR-V or pre-compiled binary (if any).
    pub binary_code: Option<Vec<u8>>,
    /// Shader stage.
    pub stage: ShaderStage,
    /// Target language.
    pub language: TargetLanguage,
}

/// Shader pipeline stage.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
#[repr(u8)]
pub enum ShaderStage {
    /// Compute shader.
    #[default]
    Compute = 0,
    /// Vertex shader.
    Vertex = 1,
    /// Tessellation control (hull) shader.
    TessellationControl = 2,
    /// Tessellation evaluation (domain) shader.
    TessellationEvaluation = 3,
    /// Geometry shader.
    Geometry = 4,
    /// Fragment (pixel) shader.
    Fragment = 5,
}

/// Number of shader stages.
pub const SHADER_STAGE_COUNT: u8 = 6;

impl ShaderStage {
    /// Whether this stage supports render scale values.
    #[must_use]
    pub const fn supports_render_scale(self) -> bool {
        matches!(self, Self::Vertex | Self::Fragment | Self::Compute)
    }

    /// Whether this is a vertex, tessellation, or geometry stage.
    #[must_use]
    pub const fn is_vtg(self) -> bool {
        matches!(
            self,
            Self::Vertex
                | Self::TessellationControl
                | Self::TessellationEvaluation
                | Self::Geometry
        )
    }
}

/// Target shading language for code generation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum TargetLanguage {
    /// GLSL text output.
    Glsl = 0,
    /// SPIR-V binary output.
    Spirv = 1,
    /// ARB assembly (legacy).
    Arb = 2,
}

/// Shader program metadata.
#[derive(Debug, Clone)]
pub struct ShaderInfo {
    /// Fragment output map.
    pub fragment_output_map: u32,
    /// Resource layout.
    pub resource_layout: ResourceLayout,
    /// Optional pipeline state for background shader compilation.
    pub pipeline_state: Option<ProgramPipelineState>,
    /// Whether this was loaded from cache.
    pub from_cache: bool,
    /// Whether any stage uses tensor core matrix operations (`HMMA`). The GPU emulation
    /// replaces most of those programs, so they are only worth compiling once they run.
    pub uses_hmma: bool,
}

// ---------------------------------------------------------------------------
// Core traits
// ---------------------------------------------------------------------------

/// GPU renderer backend -- the main entry point a graphics backend implements.
///
/// This carries no `Send + Sync` bound, so a backend whose GPU handle is
/// thread-affine (e.g. an OpenGL context) can implement it. The emulator core
/// consumes the `Send + Sync` [`Renderer`] (a `BackendRenderer` that is also
/// `Send + Sync`); a thread-affine backend is made into one by wrapping it in
/// [`crate::multithreading::ThreadedRenderer`].
///
/// Corresponds to C# `IRenderer : IDisposable`.
#[allow(clippy::too_many_arguments)]
pub trait BackendRenderer {
    /// The texture implementation.
    type Texture: Texture;
    /// The sampler implementation.
    type Sampler: Sampler;
    /// The program implementation.
    type Program: Program;
    /// The counter event implementation.
    type CounterEvent: CounterEvent;
    /// The image array implementation (over this renderer's textures).
    type ImageArray: ImageArray<Texture = Self::Texture>;
    /// The texture array implementation (over this renderer's textures/samplers).
    type TextureArray: TextureArray<Texture = Self::Texture, Sampler = Self::Sampler>;
    /// The window implementation (presents this renderer's textures).
    type Window: Window<Texture = Self::Texture>;
    /// The pipeline implementation (operates on this renderer's resource types).
    type Pipeline: Pipeline<
            Texture = Self::Texture,
            Sampler = Self::Sampler,
            Program = Self::Program,
            CounterEvent = Self::CounterEvent,
            ImageArray = Self::ImageArray,
            TextureArray = Self::TextureArray,
        >;

    /// Whether the backend prefers threaded rendering.
    fn prefer_threading(&self) -> bool;

    /// Get the pipeline.
    fn pipeline(&self) -> &Self::Pipeline;

    /// Get the pipeline for exclusive use, or `None` if the backend shares it.
    ///
    /// The render thread owns its backend, so it prefers this and the `*_mut` methods of
    /// [`Pipeline`]. A backend that returns its pipeline here can implement those without
    /// locking any state. It must be the same pipeline as [`Self::pipeline`].
    fn pipeline_mut(&mut self) -> Option<&mut Self::Pipeline> {
        None
    }

    /// Get the window surface manager.
    fn window(&self) -> &Self::Window;

    /// Number of compiled programs.
    fn program_count(&self) -> u32;

    /// Initialize the renderer.
    fn initialize(&mut self, log_level: GraphicsDebugLevel);

    /// Run an action on a background GL/VK context.
    fn background_context_action(&self, action: Box<dyn FnOnce() + Send>, always_background: bool);

    /// Create a GPU buffer.
    fn create_buffer(&self, size: i32, access: BufferAccess) -> BufferHandle;

    /// Create a GPU buffer backed by host memory.
    fn create_buffer_from_host(&self, pointer: *const u8, size: i32) -> BufferHandle;

    /// Create a sparse buffer.
    fn create_buffer_sparse(&self, storage_buffers: &[BufferRange]) -> BufferHandle;

    /// Create an image array.
    fn create_image_array(&self, size: i32, is_buffer: bool) -> Self::ImageArray;

    /// Create a shader program.
    fn create_program(&self, shaders: &[ShaderSource], info: ShaderInfo) -> Self::Program;

    /// Create a sampler.
    fn create_sampler(&self, info: SamplerCreateInfo) -> Self::Sampler;

    /// Create a texture.
    fn create_texture(&self, info: TextureCreateInfo) -> Self::Texture;

    /// Create a texture that is meant to be sampled rather than drawn to. Backends may
    /// give it less priority than render targets when VRAM runs low, but it supports
    /// everything that one from [`Self::create_texture`] does.
    fn create_sampled_texture(&self, info: TextureCreateInfo) -> Self::Texture {
        self.create_texture(info)
    }

    /// Create a texture like [`Self::create_sampled_texture`] if `is_sampled`, or like
    /// [`Self::create_texture`] otherwise, that supports everything in `caps`.
    /// Backends whose textures always do need not implement this.
    fn create_texture_with_caps(
        &self,
        info: TextureCreateInfo,
        is_sampled: bool,
        caps: TextureHostCaps,
    ) -> Self::Texture {
        let _ = caps;
        if is_sampled {
            self.create_sampled_texture(info)
        } else {
            self.create_texture(info)
        }
    }

    /// Create a sparse virtual texture (`SPARSE_BINDING | SPARSE_RESIDENCY`)
    /// backed by on-demand memory pages bound during
    /// [`Texture::upload_sparse_regions`]. Backends without sparse image
    /// residency fall back to [`Self::create_texture`].
    fn create_texture_sparse(&self, info: TextureCreateInfo) -> Self::Texture {
        self.create_texture(info)
    }

    /// Create a texture array.
    fn create_texture_array(&self, size: i32, is_buffer: bool) -> Self::TextureArray;

    /// Prepare host memory mapping for the given address range.
    fn prepare_host_mapping(&self, address: usize, size: u64) -> bool;

    /// Create a sync point.
    fn create_sync(&self, id: u64, strict: bool);

    /// Delete a buffer.
    fn delete_buffer(&self, buffer: BufferHandle);

    /// Read data from a buffer.
    fn get_buffer_data(&self, buffer: BufferHandle, offset: i32, size: i32) -> Vec<u8>;

    /// Read data from a buffer whose target GPU writes have already been
    /// synchronized via [`Self::wait_sync`]. Backends with thread-safe
    /// persistently mapped buffers can read directly off the render thread
    /// without stalling command recording or forcing a mid-frame flush.
    fn get_buffer_data_synced(&self, buffer: BufferHandle, offset: i32, size: i32) -> Vec<u8> {
        self.get_buffer_data(buffer, offset, size)
    }

    /// Non-blocking read of `[offset, offset + size)` from an already-retired
    /// readback snapshot (zero GPU stall). Returns `None` when no up-to-date
    /// retired snapshot covers the range or the backend does not retain retired
    /// snapshots.
    fn try_get_retired_buffer_data(
        &self,
        _buffer: BufferHandle,
        _offset: i32,
        _size: i32,
    ) -> Option<Vec<u8>> {
        None
    }

    /// Query backend capabilities.
    fn get_capabilities(&self) -> Capabilities;

    /// Get the current sync point.
    fn get_current_sync(&self) -> u64;

    /// Latest sync point for which everything that was deleted before its creation is gone.
    ///
    /// That can be later than [`Self::get_current_sync`], as backends keep what the GPU may
    /// still use, and do not look all the time whether it has finished.
    fn get_cleanup_sync(&self) -> u64 {
        self.get_current_sync()
    }

    /// Get hardware info.
    fn get_hardware_info(&self) -> HardwareInfo;

    /// Load a pre-compiled program binary.
    fn load_program_binary(
        &self,
        program_binary: &[u8],
        has_fragment_shader: bool,
        info: ShaderInfo,
    ) -> Self::Program;

    /// Write data to a buffer.
    ///
    /// Every later draw and dispatch sees the data, also when it reads the buffer through
    /// a raw device address.
    fn set_buffer_data(&self, buffer: BufferHandle, offset: i32, data: &[u8]);

    /// Write data that a guest engine wrote in between two draws, like a constant buffer
    /// update, an inline upload, or a DMA copy.
    ///
    /// Later draws that bind the buffer see the data like with [`Self::set_buffer_data`].
    /// Draws that only read memory through raw device addresses need not see it before
    /// [`Pipeline::publish_buffer_writes`]: the guest's shaders may read stale data from
    /// their caches as well until the guest invalidates these.
    fn set_buffer_data_engine(&self, buffer: BufferHandle, offset: i32, data: &[u8]) {
        self.set_buffer_data(buffer, offset, data);
    }

    /// Uploads bytes from guest CPU RAM during lazy buffer synchronization.
    ///
    /// Unlike GPU-timeline inline writes (`UpdateUniformBuffer`, `Inline2Memory`,
    /// `CopyBuffer`), lazy CPU-RAM synchronization represents bytes already
    /// present in guest memory before the current command buffer began, so the
    /// backend may hoist them ahead of read-only BDA draws in the same submission
    /// when the written range was not yet used or GPU-written in that submission.
    ///
    /// Like with [`Self::set_buffer_data_engine`], draws that only read memory through raw
    /// device addresses need not see the bytes before [`Pipeline::publish_buffer_writes`].
    fn set_buffer_data_cpu_sync(&self, buffer: BufferHandle, offset: i32, data: &[u8]) {
        self.set_buffer_data(buffer, offset, data);
    }

    /// Batched variant of [`Self::set_buffer_data_cpu_sync`] uploading multiple
    /// `(offset, bytes)` spans into the same `buffer` under one backend lock and
    /// staging allocation.
    fn set_buffer_data_batch_cpu_sync(&self, buffer: BufferHandle, spans: &[(i32, &[u8])]) {
        for &(offset, data) in spans {
            self.set_buffer_data_cpu_sync(buffer, offset, data);
        }
    }

    /// Upload multiple disjoint slices of a shared owned buffer (`bytes`) to
    /// `buffer` on the CPU-sync path without copying `bytes` into the batch stream.
    ///
    /// Each span is `(dst_offset, src_offset, len)` uploading
    /// `&bytes[src_offset as usize..(src_offset + len) as usize]` to `dst_offset`.
    fn set_buffer_data_batch_cpu_sync_owned(
        &self,
        buffer: BufferHandle,
        bytes: std::sync::Arc<Vec<u8>>,
        spans: &[(i32, u32, u32)],
    ) {
        if spans.is_empty() {
            return;
        }
        let mut tmp: Vec<(i32, &[u8])> = Vec::with_capacity(spans.len());
        for &(dst_offset, src_offset, len) in spans {
            let start = src_offset as usize;
            let end = start + len as usize;
            tmp.push((dst_offset, &bytes[start..end]));
        }
        self.set_buffer_data_batch_cpu_sync(buffer, &tmp);
    }

    /// Populates zero-copy CPU-sync upload spans directly into the renderer's
    /// staging arena via `fill`, rolling back with zero commands if `fill`
    /// commits no spans.
    ///
    /// `fill` receives a [`CpuSyncStaging`] writer and an output span slice
    /// `(dst_offset, rel_src_offset, len)` and returns the number of spans
    /// written into `out_spans` (`<= out_spans.len()`).
    fn set_buffer_data_cpu_sync_with(
        &self,
        buffer: BufferHandle,
        max_spans: usize,
        fill: &mut dyn FnMut(&mut CpuSyncStaging<'_>, &mut [CpuSyncSpan]) -> usize,
    ) {
        if max_spans == 0 {
            return;
        }
        let mut tmp = Vec::new();
        let mut staging = CpuSyncStaging::new(&mut tmp);
        let mut spans = vec![(0_i32, 0_usize, 0_usize); max_spans];
        let count = fill(&mut staging, &mut spans).min(max_spans);
        let (_, committed) = staging.finish();
        if count == 0 || committed == 0 {
            return;
        }
        if count == 1 {
            let (offset, rel, len) = spans[0];
            self.set_buffer_data_cpu_sync(buffer, offset, &tmp[rel..rel + len]);
        } else {
            let mut batch: Vec<(i32, &[u8])> = Vec::with_capacity(count);
            for &(offset, rel, len) in &spans[..count] {
                batch.push((offset, &tmp[rel..rel + len]));
            }
            self.set_buffer_data_batch_cpu_sync(buffer, &batch);
        }
    }

    /// Inline UBO data update from `UNIFORM_BUFFER_UPDATE_DATA` into a pure-UBO
    /// buffer (never GPU-modified or bound as storage/DMA target), allowing the
    /// backend to elide unnecessary BDA render-pass mirror splits until a shader
    /// data cache invalidation or BDA-writing draw occurs.
    fn set_buffer_data_ubo_inline(&self, buffer: BufferHandle, offset: i32, data: &[u8]) {
        self.set_buffer_data(buffer, offset, data);
    }

    /// Upload an inline uniform buffer update via zero-copy staging callback.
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
        let Ok(offset_i32) = i32::try_from(offset) else {
            return;
        };
        let mut tmp = vec![0u8; size];
        write_fn(&mut tmp);
        self.set_buffer_data_ubo_inline(buffer, offset_i32, &tmp);
    }

    /// Whether buffers in host memory are cached by the CPU, so that reading them
    /// back is as fast as reading any other memory. Usually the case for GPUs that
    /// share their memory with the CPU.
    fn host_buffers_are_cached(&self) -> bool {
        false
    }

    /// Whether every non-sparse buffer allocated by this backend lives in
    /// CPU-visible cached host memory (true on UMA integrated GPUs where VRAM is
    /// shared host RAM and no unmapped device-local buffers are allocated).
    fn all_buffers_are_host_visible(&self) -> bool {
        false
    }

    /// Returns the 64-bit GPU device address (`VkDeviceAddress`) of `buffer`,
    /// or `0` if buffer device addresses are unsupported or the handle is invalid.
    fn get_buffer_device_address(&self, _buffer: BufferHandle) -> u64 {
        0
    }

    /// Returns `(mapped_ptr_addr, byte_size, is_host_coherent)` for a
    /// persistently mapped host-visible `BufferAccess::STREAM` buffer owned
    /// exclusively by a CPU ring updater, or `None` if direct mapped writes
    /// are unsupported or ineligible for `buffer`.
    ///
    /// Callers writing directly through `mapped_ptr_addr` must verify
    /// `is_host_coherent` is `true`, never expose `buffer` to GPU writes or
    /// BDA, only write into non-overlapping ring slots ahead of binding and
    /// submission, and clear the cached pointer before calling
    /// [`Self::delete_buffer`].
    fn get_stream_buffer_mapped_ptr(&self, _buffer: BufferHandle) -> Option<(usize, usize, bool)> {
        None
    }

    /// Imports an existing aligned host memory slice zero-copy as a GPU buffer
    /// (e.g. via `VK_EXT_external_memory_host`), returning `BufferHandle::NULL`
    /// if unsupported or alignment/commit requirements are not met.
    fn create_buffer_from_host_memory(&self, _host_ptr: usize, _size: i32) -> BufferHandle {
        BufferHandle::NULL
    }

    /// Update performance counters.
    fn update_counters(&self);

    /// Lock-free hint indicating whether the backend has completed GPU counter
    /// spans or newly retired submissions awaiting [`Self::update_counters`].
    ///
    /// Backends that cannot cheaply check off the render thread keep the
    /// default `true` so callers always dispatch [`Self::update_counters`].
    fn has_ready_counters(&self) -> bool {
        true
    }

    /// Lock-free monotonic generation bumped whenever any backend counter event
    /// finishes resolving, allowing `MemoryManager` writeback sweeps to skip
    /// scanning pending counters when no new results have arrived.
    ///
    /// Backends that do not track a resolution generation keep the default
    /// `u64::MAX`, which disables generation-based skipping.
    fn resolved_counter_generation(&self) -> u64 {
        u64::MAX
    }

    /// Lock-free monotonic generation bumped whenever a counter resolves
    /// immediately out-of-band from the GPU hardware query FIFO (for example
    /// an immediately-resolved zero-draw counter on a threaded render stream).
    ///
    /// Backends that do not separately track out-of-order immediate counters
    /// keep the default `u64::MAX`, which preserves full FIFO tail scanning.
    fn immediate_counter_generation(&self) -> u64 {
        u64::MAX
    }

    /// Per-frame setup.
    fn pre_frame(&self);

    /// Optional idle timeout for flushing a deferred strict/readback command
    /// buffer when the render-thread command queue goes empty.
    fn strict_flush_idle_timeout(&self) -> Option<std::time::Duration> {
        None
    }

    /// Flush any overdue deferred strict/readback command buffer on
    /// render-thread idle.
    fn flush_overdue_strict_sync(&self) {}

    /// Report a counter event.
    fn report_counter(
        &self,
        counter_type: CounterType,
        divisor: f32,
        host_reserved: bool,
    ) -> Self::CounterEvent;

    /// Report a counter event, returning either an immediately known result or
    /// a (potentially pooled) `Arc<dyn CounterEvent>` to avoid caller-side
    /// `Arc::new` heap allocations on hot query paths.
    fn report_counter_arc(
        &self,
        counter_type: CounterType,
        divisor: f32,
        host_reserved: bool,
    ) -> ReportedCounter
    where
        Self::CounterEvent: 'static,
    {
        let evt = self.report_counter(counter_type, divisor, host_reserved);
        evt.poll_result().map_or_else(
            || ReportedCounter::Pending(Arc::new(evt)),
            ReportedCounter::Ready,
        )
    }

    /// Like [`Self::report_counter_arc`], attaching an optional
    /// `(tag, notifier)` so threaded render streams push `tag` directly into
    /// `notifier` when the counter resolves immediately on the render thread
    /// without bumping the coarse immediate-counter generation.
    fn report_counter_arc_with_notify(
        &self,
        counter_type: CounterType,
        divisor: f32,
        host_reserved: bool,
        _tag: u64,
        _notifier: Option<&Arc<ImmediateCounterQueue>>,
    ) -> ReportedCounter
    where
        Self::CounterEvent: 'static,
    {
        self.report_counter_arc(counter_type, divisor, host_reserved)
    }

    /// Reset a counter.
    fn reset_counter(&self, counter_type: CounterType);

    /// Wait for a sync point.
    fn wait_sync(&self, id: u64);

    /// Adjust the backend's lock-free count of guest threads actively waiting
    /// in [`Self::wait_sync`] (`+1` on entry, `-1` on exit). Backends that do
    /// not defer command-buffer flushes keep the default no-op.
    fn note_guest_sync_waiter(&self, _delta: i32) {}

    /// Callback type for interrupt actions.
    type InterruptAction: Fn(Box<dyn FnOnce() + Send>) + Send + Sync + ?Sized;

    /// Set the interrupt action callback.
    fn set_interrupt_action(&self, action: Box<Self::InterruptAction>);

    /// Capture a screenshot.
    fn screenshot(&self) -> Option<ScreenCaptureImageInfo>;

    /// Persist any backend-level caches (e.g. Vulkan `VkPipelineCache`) to disk.
    /// May return before the data is written; [`Self::shutdown`] waits for it.
    /// Default implementation is a no-op.
    fn flush_caches(&self) {}

    /// Flush any buffered commands in a threaded command stream to the backend
    /// render thread without blocking. Default implementation is a no-op.
    fn flush_commands(&self) {}

    /// Emit backend memory/resource diagnostic summary to stderr (enabled when
    /// `RYUJINX_DIAG_STATS=1`). Default implementation is a no-op.
    fn dump_diag_stats(&self) {}

    /// Returns live `(used_vram_mib, budget_vram_mib)` for the primary
    /// device-local VRAM heap, or `(0, 0)` when unavailable.
    fn vram_usage_mib(&self) -> (u64, u64) {
        (0, 0)
    }

    /// Cumulative bytes spilled from `DEVICE_LOCAL` VRAM into system RAM on
    /// low-VRAM discrete GPUs, or `0` when no overflow spilling occurred.
    fn vram_spill_bytes(&self) -> u64 {
        0
    }

    /// Bytes included in the used VRAM of [`Self::vram_usage_mib`] that the backend holds
    /// but can still hand out to small resources, or `0` when unknown. Never blocks.
    fn vram_suballocator_free_bytes(&self) -> u64 {
        0
    }

    /// Returns `true` while the foreground render thread is actively compiling
    /// a graphics/compute pipeline (or within a short post-compile cooldown),
    /// allowing background pre-warm workers to yield CPU and driver compiler
    /// memory cleanly.
    fn is_foreground_pso_compiling(&self) -> bool {
        false
    }

    /// Snapshot `[offset..offset+size)` of `handle` into a host-cached readback
    /// ring before `sync_id` is recorded, invoking `on_retire` once the GPU
    /// submission carrying the snapshot completes. Returns `true` if queued.
    #[allow(clippy::type_complexity)]
    fn snapshot_buffer_for_readback(
        &self,
        _handle: BufferHandle,
        _offset: usize,
        _size: usize,
        _sync_id: u64,
        _on_retire: Box<dyn FnOnce(&[u8]) + Send>,
    ) -> bool {
        false
    }

    /// Announce that the session is over, so nothing rendered from now on is ever
    /// shown. The backend may skip rendering commands (draws, dispatches, clears,
    /// uploads, presents, pipeline compiles), including those already queued, but
    /// still has to release resources.
    ///
    /// Must not block. Can be called early, from any thread, and more than once;
    /// [`Self::shutdown`] implies it. Default is a no-op.
    fn begin_shutdown(&self) {}

    /// Deterministically drains and joins any backend render thread before
    /// process exit so Vulkan/driver resources tear down cleanly. Default is a
    /// no-op.
    fn shutdown(&self) {}
}

/// A [`BackendRenderer`] that is also `Send + Sync`.
///
/// This is the renderer interface the emulator core consumes. Any `Send + Sync`
/// backend (e.g. Vulkan) is one automatically; a thread-affine backend becomes
/// one by wrapping it in [`crate::multithreading::ThreadedRenderer`].
pub trait Renderer: BackendRenderer + Send + Sync {}

impl<T: BackendRenderer + Send + Sync> Renderer for T {}

/// Defines the `*_mut` methods of [`Pipeline`], which call the ones they are named after.
macro_rules! exclusive_methods {
    ($($(#[$attr:meta])* $name_mut:ident => $name:ident($($arg:ident: $ty:ty),* $(,)?);)*) => {$(
        $(#[$attr])*
        #[doc = concat!("[`Self::", stringify!($name), "`] for the exclusive user of the pipeline.")]
        fn $name_mut(&mut self, $($arg: $ty),*) {
            self.$name($($arg),*);
        }
    )*};
}

/// GPU command pipeline.
///
/// Corresponds to C# `IPipeline` (~50 methods).
///
/// The render thread calls the `*_mut` variant of a method if the backend implements
/// [`BackendRenderer::pipeline_mut`]. By default these do the same as the methods they are
/// named after. A backend that overrides one has to keep it that way: both can be called
/// on the same pipeline, in any order.
#[allow(clippy::too_many_arguments)]
pub trait Pipeline: Send + Sync {
    /// Associated texture type for this pipeline.
    type Texture: Texture;
    /// Associated sampler type.
    type Sampler: Sampler;
    /// Associated program type.
    type Program: Program;
    /// Associated counter event type.
    type CounterEvent: CounterEvent;
    /// Associated image array type.
    type ImageArray: ImageArray;
    /// Associated texture array type.
    type TextureArray: TextureArray;

    /// Memory barrier.
    fn barrier(&self);
    /// Begin transform feedback.
    fn begin_transform_feedback(&self, topology: PrimitiveTopology);
    /// Clear a buffer to a value.
    fn clear_buffer(&self, dest: BufferHandle, offset: i32, size: i32, value: u32);
    /// Clear render target color.
    fn clear_render_target_color(
        &self,
        index: i32,
        layer: i32,
        layer_count: i32,
        component_mask: u32,
        color: ColorF,
    );
    /// Clear render target depth/stencil.
    fn clear_render_target_depth_stencil(
        &self,
        layer: i32,
        layer_count: i32,
        depth_value: f32,
        depth_mask: bool,
        stencil_value: i32,
        stencil_mask: i32,
    );
    /// Command buffer barrier.
    fn command_buffer_barrier(&self);
    /// Copy between buffers.
    fn copy_buffer(
        &self,
        src: BufferHandle,
        dst: BufferHandle,
        src_offset: i32,
        dst_offset: i32,
        size: i32,
    );
    /// Dispatch compute.
    fn dispatch_compute(&self, groups_x: i32, groups_y: i32, groups_z: i32);
    /// Dispatch compute indirectly from a 3x`u32` `{x, y, z}` command in `indirect_buffer`.
    fn dispatch_compute_indirect(&self, _indirect_buffer: BufferRange) {}
    /// Begins a batch of independent compute dispatches writing to disjoint
    /// buffer slices, allowing the backend to elide inter-dispatch barriers.
    fn begin_independent_compute_batch(&self) {}
    /// Ends a batch of independent compute dispatches.
    fn end_independent_compute_batch(&self) {}
    /// Signals a guest GPU shader data cache invalidation (`InvalidateShaderCaches`,
    /// `WaitForIdle`, or compute QMD data-cache invalidate) so deferred inline UBO
    /// mirrors are drained before subsequent BDA reads.
    fn invalidate_shader_data_cache(&self) {}
    /// Draw primitives.
    fn draw(&self, vertex_count: i32, instance_count: i32, first_vertex: i32, first_instance: i32);
    /// Draw indexed.
    fn draw_indexed(
        &self,
        index_count: i32,
        instance_count: i32,
        first_index: i32,
        first_vertex: i32,
        first_instance: i32,
    );
    /// Draw indexed indirect.
    fn draw_indexed_indirect(&self, indirect_buffer: BufferRange);
    /// Draw indexed indirect with count.
    fn draw_indexed_indirect_count(
        &self,
        indirect_buffer: BufferRange,
        parameter_buffer: BufferRange,
        max_draw_count: i32,
        stride: i32,
    );
    /// Draw indirect.
    fn draw_indirect(&self, indirect_buffer: BufferRange);
    /// Draw indirect with count.
    fn draw_indirect_count(
        &self,
        indirect_buffer: BufferRange,
        parameter_buffer: BufferRange,
        max_draw_count: i32,
        stride: i32,
    );
    /// Draw textured rectangle.
    fn draw_texture(
        &self,
        texture: &Self::Texture,
        sampler: &Self::Sampler,
        src_region: Extents2DF,
        dst_region: Extents2DF,
    );
    /// End transform feedback.
    fn end_transform_feedback(&self);
    /// Set alpha test state.
    fn set_alpha_test(&self, enable: bool, reference: f32, op: CompareOp);
    /// Set advanced blend.
    fn set_blend_state_advanced(&self, blend: AdvancedBlendDescriptor);
    /// Set per-target blend state.
    fn set_blend_state(&self, index: i32, blend: BlendDescriptor);
    /// Set depth bias.
    fn set_depth_bias(&self, enables: PolygonModeMask, factor: f32, units: f32, clamp: f32);
    /// Set depth clamp.
    fn set_depth_clamp(&self, clamp: bool);
    /// Set depth mode.
    fn set_depth_mode(&self, mode: DepthMode);
    /// Set depth test.
    fn set_depth_test(&self, depth_test: DepthTestDescriptor);
    /// Set face culling.
    fn set_face_culling(&self, enable: bool, face: Face);
    /// Set front face winding.
    fn set_front_face(&self, front_face: FrontFace);
    /// Set index buffer.
    fn set_index_buffer(&self, buffer: BufferRange, index_type: IndexType);
    /// Bind an image to a shader stage.
    fn set_image(&self, stage: ShaderStage, binding: i32, texture: &Self::Texture);
    /// Bind multiple storage image slots for `stage` in a single batch.
    fn set_images(&self, stage: ShaderStage, bindings: &[(i32, &Self::Texture)]) {
        for &(binding, texture) in bindings {
            self.set_image(stage, binding, texture);
        }
    }
    /// Bind an image array.
    fn set_image_array(&self, stage: ShaderStage, binding: i32, array: &Self::ImageArray);
    /// Bind an image array (separate set).
    fn set_image_array_separate(
        &self,
        stage: ShaderStage,
        set_index: i32,
        array: &Self::ImageArray,
    );
    /// Set line parameters.
    fn set_line_parameters(&self, width: f32, smooth: bool);
    /// Set logical operation.
    fn set_logic_op_state(&self, enable: bool, op: LogicalOp);
    /// Set multisample state.
    fn set_multisample_state(&self, multisample: MultisampleDescriptor);
    /// Set tessellation patch parameters.
    fn set_patch_parameters(&self, vertices: i32, outer_level: &[f32], inner_level: &[f32]);
    /// Set point parameters.
    fn set_point_parameters(
        &self,
        size: f32,
        is_program_point_size: bool,
        enable_point_sprite: bool,
        origin: Origin,
    );
    /// Set polygon mode.
    fn set_polygon_mode(&self, front_mode: PolygonMode, back_mode: PolygonMode);
    /// Set primitive restart.
    fn set_primitive_restart(&self, enable: bool, index: i32);
    /// Set primitive topology.
    fn set_primitive_topology(&self, topology: PrimitiveTopology);
    /// Set the active shader program.
    fn set_program(&self, program: &Self::Program);
    /// Set rasterizer discard.
    fn set_rasterizer_discard(&self, discard: bool);
    /// Set render target color masks.
    fn set_render_target_color_masks(&self, component_mask: &[u32]);
    /// Set render targets (preserving sparse `None` slots for MRT `VK_ATTACHMENT_UNUSED` / `GL_NONE`).
    fn set_render_targets(
        &self,
        colors: &[Option<&Self::Texture>],
        depth_stencil: Option<&Self::Texture>,
    );
    /// Set scissor regions.
    fn set_scissors(&self, regions: &[Rectangle<i32>]);
    /// Set stencil test.
    fn set_stencil_test(&self, stencil_test: StencilTestDescriptor);
    /// Set storage buffers.
    fn set_storage_buffers(&self, buffers: &[BufferAssignment]);
    /// Bind a texture and optional sampler (null/dummy sampler when `None`,
    /// e.g. for `texelFetch`/`TLD` or buffer textures).
    fn set_texture_and_sampler(
        &self,
        stage: ShaderStage,
        binding: i32,
        texture: &Self::Texture,
        sampler: Option<&Self::Sampler>,
    );
    /// Bind a batch of textures and optional samplers for `stage` in one call.
    #[allow(clippy::type_complexity)]
    fn set_textures_and_samplers(
        &self,
        stage: ShaderStage,
        binds: &[(i32, &Self::Texture, Option<&Self::Sampler>)],
    ) {
        for &(binding, texture, sampler) in binds {
            self.set_texture_and_sampler(stage, binding, texture, sampler);
        }
    }
    /// Clear a texture/sampler binding so draws sample the backend null/dummy
    /// texture rather than a stale texture from a previous draw.
    fn unbind_texture(&self, _stage: ShaderStage, _binding: i32) {}
    /// Bind a texture array.
    fn set_texture_array(&self, stage: ShaderStage, binding: i32, array: &Self::TextureArray);
    /// Bind a texture array (separate set).
    fn set_texture_array_separate(
        &self,
        stage: ShaderStage,
        set_index: i32,
        array: &Self::TextureArray,
    );
    /// Set transform feedback buffers.
    fn set_transform_feedback_buffers(&self, buffers: &[BufferRange]);
    /// Set uniform buffers.
    fn set_uniform_buffers(&self, buffers: &[BufferAssignment]);
    /// Set user clip distance. The shaders get the mask from the support buffer and write `0.0`
    /// to disabled clip distances, so backends that clip against all of them can ignore this.
    fn set_user_clip_distance(&self, index: i32, enable_clip: bool);
    /// Commit any updated graphics draw buffers (index, vertex, storage, and
    /// uniform buffers) in a single call, allowing backends to acquire pipeline
    /// state locks once instead of up to four times per draw.
    ///
    /// `None` for `index_buffer` or `vertex_buffers`, and empty slices for
    /// `storage_buffers` or `uniform_buffers`, leave the corresponding bindings
    /// unchanged.
    fn commit_graphics_draw_buffers(
        &self,
        index_buffer: Option<(BufferRange, IndexType)>,
        vertex_buffers: Option<&[VertexBufferDescriptor]>,
        storage_buffers: &[BufferAssignment],
        uniform_buffers: &[BufferAssignment],
    ) {
        if let Some((buffer, index_type)) = index_buffer {
            self.set_index_buffer(buffer, index_type);
        }
        if let Some(vertex_buffers) = vertex_buffers {
            self.set_vertex_buffers(vertex_buffers);
        }
        if !storage_buffers.is_empty() {
            self.set_storage_buffers(storage_buffers);
        }
        if !uniform_buffers.is_empty() {
            self.set_uniform_buffers(uniform_buffers);
        }
    }
    /// Set vertex attributes.
    fn set_vertex_attribs(&self, vertex_attribs: &[VertexAttribDescriptor]);
    /// Set vertex buffers.
    fn set_vertex_buffers(&self, vertex_buffers: &[VertexBufferDescriptor]);
    /// Set viewports.
    fn set_viewports(&self, viewports: &[Viewport]);
    /// Texture memory barrier.
    fn texture_barrier(&self);
    /// Tiled texture memory barrier.
    fn texture_barrier_tiled(&self);
    /// Make all earlier [`BackendRenderer::set_buffer_data_engine`] and
    /// [`BackendRenderer::set_buffer_data_cpu_sync`] writes visible to later draws that read
    /// memory through raw device addresses.
    ///
    /// Called before such a draw if the guest invalidated its shader caches or waited for
    /// its GPU since the last one. Backends that never defer these writes need not do
    /// anything.
    fn publish_buffer_writes(&self) {}
    /// Try host-accelerated conditional rendering.
    fn try_host_conditional_rendering_value(
        &self,
        value: &Self::CounterEvent,
        compare: u64,
        is_equal: bool,
    ) -> bool;
    /// Try host-accelerated conditional rendering with two counters.
    fn try_host_conditional_rendering_event(
        &self,
        value: &Self::CounterEvent,
        compare: &Self::CounterEvent,
        is_equal: bool,
    ) -> bool;
    /// Begin host conditional rendering against a constant value without
    /// reporting back whether the host could predicate it.
    ///
    /// Only called for counters whose
    /// [`CounterEvent::supports_host_conditional_rendering`] returned `true`, and
    /// by then the caller has already committed to host predication. A backend
    /// that opts in must therefore honor the condition even when
    /// [`Self::try_host_conditional_rendering_value`] would decline.
    fn begin_host_conditional_rendering_value(
        &self,
        value: &Self::CounterEvent,
        compare: u64,
        is_equal: bool,
    ) {
        let _ = self.try_host_conditional_rendering_value(value, compare, is_equal);
    }
    /// Two-counter variant of [`Self::begin_host_conditional_rendering_value`],
    /// with the same contract.
    fn begin_host_conditional_rendering_event(
        &self,
        value: &Self::CounterEvent,
        compare: &Self::CounterEvent,
        is_equal: bool,
    ) {
        let _ = self.try_host_conditional_rendering_event(value, compare, is_equal);
    }
    /// End host conditional rendering.
    fn end_host_conditional_rendering(&self);
    /// Dynamic-dispatch entry point for host-accelerated conditional rendering
    /// against a constant value (used by GPU engine code holding `dyn CounterEvent`).
    fn try_host_conditional_rendering_dyn_value(
        &self,
        value: &dyn CounterEvent,
        compare: u64,
        is_equal: bool,
    ) -> bool {
        let _ = (value, compare, is_equal);
        false
    }
    /// Dynamic-dispatch entry point for host-accelerated conditional rendering
    /// comparing two counter events (used by GPU engine code holding `dyn CounterEvent`).
    fn try_host_conditional_rendering_dyn_event(
        &self,
        value: &dyn CounterEvent,
        compare: &dyn CounterEvent,
        is_equal: bool,
    ) -> bool {
        let _ = (value, compare, is_equal);
        false
    }

    // Draws and dispatches.
    exclusive_methods! {
        draw_mut => draw(
            vertex_count: i32,
            instance_count: i32,
            first_vertex: i32,
            first_instance: i32,
        );
        draw_indexed_mut => draw_indexed(
            index_count: i32,
            instance_count: i32,
            first_index: i32,
            first_vertex: i32,
            first_instance: i32,
        );
        draw_indirect_mut => draw_indirect(indirect_buffer: BufferRange);
        draw_indirect_count_mut => draw_indirect_count(
            indirect_buffer: BufferRange,
            parameter_buffer: BufferRange,
            max_draw_count: i32,
            stride: i32,
        );
        draw_indexed_indirect_mut => draw_indexed_indirect(indirect_buffer: BufferRange);
        draw_indexed_indirect_count_mut => draw_indexed_indirect_count(
            indirect_buffer: BufferRange,
            parameter_buffer: BufferRange,
            max_draw_count: i32,
            stride: i32,
        );
        draw_texture_mut => draw_texture(
            texture: &Self::Texture,
            sampler: &Self::Sampler,
            src_region: Extents2DF,
            dst_region: Extents2DF,
        );
        dispatch_compute_mut => dispatch_compute(groups_x: i32, groups_y: i32, groups_z: i32);
        dispatch_compute_indirect_mut => dispatch_compute_indirect(indirect_buffer: BufferRange);
        begin_independent_compute_batch_mut => begin_independent_compute_batch();
        end_independent_compute_batch_mut => end_independent_compute_batch();
    }

    // Clears, copies, and barriers.
    exclusive_methods! {
        clear_render_target_color_mut => clear_render_target_color(
            index: i32,
            layer: i32,
            layer_count: i32,
            component_mask: u32,
            color: ColorF,
        );
        clear_render_target_depth_stencil_mut => clear_render_target_depth_stencil(
            layer: i32,
            layer_count: i32,
            depth_value: f32,
            depth_mask: bool,
            stencil_value: i32,
            stencil_mask: i32,
        );
        clear_buffer_mut => clear_buffer(dest: BufferHandle, offset: i32, size: i32, value: u32);
        copy_buffer_mut => copy_buffer(
            src: BufferHandle,
            dst: BufferHandle,
            src_offset: i32,
            dst_offset: i32,
            size: i32,
        );
        barrier_mut => barrier();
        command_buffer_barrier_mut => command_buffer_barrier();
        texture_barrier_mut => texture_barrier();
        texture_barrier_tiled_mut => texture_barrier_tiled();
        publish_buffer_writes_mut => publish_buffer_writes();
        invalidate_shader_data_cache_mut => invalidate_shader_data_cache();
    }

    // Program, render targets, and resource bindings.
    exclusive_methods! {
        set_program_mut => set_program(program: &Self::Program);
        set_render_targets_mut => set_render_targets(
            colors: &[Option<&Self::Texture>],
            depth_stencil: Option<&Self::Texture>,
        );
        set_image_mut => set_image(stage: ShaderStage, binding: i32, texture: &Self::Texture);
        set_images_mut => set_images(stage: ShaderStage, bindings: &[(i32, &Self::Texture)]);
        set_image_array_mut => set_image_array(
            stage: ShaderStage,
            binding: i32,
            array: &Self::ImageArray,
        );
        set_image_array_separate_mut => set_image_array_separate(
            stage: ShaderStage,
            set_index: i32,
            array: &Self::ImageArray,
        );
        set_texture_and_sampler_mut => set_texture_and_sampler(
            stage: ShaderStage,
            binding: i32,
            texture: &Self::Texture,
            sampler: Option<&Self::Sampler>,
        );
        #[allow(clippy::type_complexity)]
        set_textures_and_samplers_mut => set_textures_and_samplers(
            stage: ShaderStage,
            binds: &[(i32, &Self::Texture, Option<&Self::Sampler>)],
        );
        unbind_texture_mut => unbind_texture(stage: ShaderStage, binding: i32);
        set_texture_array_mut => set_texture_array(
            stage: ShaderStage,
            binding: i32,
            array: &Self::TextureArray,
        );
        set_texture_array_separate_mut => set_texture_array_separate(
            stage: ShaderStage,
            set_index: i32,
            array: &Self::TextureArray,
        );
        set_storage_buffers_mut => set_storage_buffers(buffers: &[BufferAssignment]);
        set_uniform_buffers_mut => set_uniform_buffers(buffers: &[BufferAssignment]);
        set_transform_feedback_buffers_mut => set_transform_feedback_buffers(
            buffers: &[BufferRange],
        );
        set_index_buffer_mut => set_index_buffer(buffer: BufferRange, index_type: IndexType);
        set_vertex_attribs_mut => set_vertex_attribs(vertex_attribs: &[VertexAttribDescriptor]);
        set_vertex_buffers_mut => set_vertex_buffers(vertex_buffers: &[VertexBufferDescriptor]);
        commit_graphics_draw_buffers_mut => commit_graphics_draw_buffers(
            index_buffer: Option<(BufferRange, IndexType)>,
            vertex_buffers: Option<&[VertexBufferDescriptor]>,
            storage_buffers: &[BufferAssignment],
            uniform_buffers: &[BufferAssignment],
        );
    }

    // Fixed-function state.
    exclusive_methods! {
        set_primitive_topology_mut => set_primitive_topology(topology: PrimitiveTopology);
        set_blend_state_mut => set_blend_state(index: i32, blend: BlendDescriptor);
        set_blend_state_advanced_mut => set_blend_state_advanced(blend: AdvancedBlendDescriptor);
        set_depth_bias_mut => set_depth_bias(
            enables: PolygonModeMask,
            factor: f32,
            units: f32,
            clamp: f32,
        );
        set_depth_clamp_mut => set_depth_clamp(clamp: bool);
        set_depth_mode_mut => set_depth_mode(mode: DepthMode);
        set_depth_test_mut => set_depth_test(depth_test: DepthTestDescriptor);
        set_face_culling_mut => set_face_culling(enable: bool, face: Face);
        set_front_face_mut => set_front_face(front_face: FrontFace);
        set_alpha_test_mut => set_alpha_test(enable: bool, reference: f32, op: CompareOp);
        set_line_parameters_mut => set_line_parameters(width: f32, smooth: bool);
        set_logic_op_state_mut => set_logic_op_state(enable: bool, op: LogicalOp);
        set_multisample_state_mut => set_multisample_state(multisample: MultisampleDescriptor);
        set_patch_parameters_mut => set_patch_parameters(
            vertices: i32,
            outer_level: &[f32],
            inner_level: &[f32],
        );
        set_point_parameters_mut => set_point_parameters(
            size: f32,
            is_program_point_size: bool,
            enable_point_sprite: bool,
            origin: Origin,
        );
        set_polygon_mode_mut => set_polygon_mode(front_mode: PolygonMode, back_mode: PolygonMode);
        set_primitive_restart_mut => set_primitive_restart(enable: bool, index: i32);
        set_rasterizer_discard_mut => set_rasterizer_discard(discard: bool);
        set_render_target_color_masks_mut => set_render_target_color_masks(
            component_mask: &[u32],
        );
        set_scissors_mut => set_scissors(regions: &[Rectangle<i32>]);
        set_stencil_test_mut => set_stencil_test(stencil_test: StencilTestDescriptor);
        set_user_clip_distance_mut => set_user_clip_distance(index: i32, enable_clip: bool);
        set_viewports_mut => set_viewports(viewports: &[Viewport]);
    }
}

/// GPU texture.
///
/// Corresponds to C# `ITexture`.
pub trait Texture: Send + Sync {
    /// Width in texels.
    fn width(&self) -> i32;
    /// Height in texels.
    fn height(&self) -> i32;
    /// Whether this texture can be bound as a storage image. If not, one created with
    /// [`TextureHostCaps::force_storage_usage`] can. Also `true` if no texture with this
    /// format could. Must be cheap and safe to call from any thread.
    fn has_storage_usage(&self) -> bool {
        true
    }
    /// Whether [`Self::create_view`] accepts all formats with texels of the same size,
    /// not just those with [`crate::Format::is_same_or_srgb_twin`]. If not, one created
    /// with [`TextureHostCaps::force_unrestricted_mutable`] does. Must be cheap and safe
    /// to call from any thread.
    fn has_unrestricted_views(&self) -> bool {
        true
    }
    /// Whether this texture's backing image resides in GPU-accessible
    /// non-`DEVICE_LOCAL` system memory rather than dedicated GPU VRAM. Must be
    /// cheap and safe to call from any thread.
    fn is_system_memory(&self) -> bool {
        false
    }
    /// Copy entire texture to another.
    fn copy_to(&self, dest: &Self, first_layer: i32, first_level: i32);
    /// Copy specific layer/level.
    fn copy_to_layer(
        &self,
        dest: &Self,
        src_layer: i32,
        dst_layer: i32,
        src_level: i32,
        dst_level: i32,
    );
    /// Copy with region blit.
    fn copy_to_region(
        &self,
        dest: &Self,
        src_region: crate::types::Extents2D,
        dst_region: crate::types::Extents2D,
        linear_filter: bool,
    );
    /// Copy with region blit, decoding sRGB-encoded source RGB values to linear
    /// light before writing to a linear destination image (used by accelerated
    /// Switch 2 neural upscalers that fuse sRGB -> Linear EOTF on `R10G10B10A2Unorm`
    /// outputs). Backends without a dedicated EOTF pass fall back to
    /// [`Self::copy_to_region`].
    fn copy_to_region_srgb_to_linear(
        &self,
        dest: &Self,
        src_region: crate::types::Extents2D,
        dst_region: crate::types::Extents2D,
        linear_filter: bool,
    ) {
        self.copy_to_region(dest, src_region, dst_region, linear_filter);
    }
    /// Copy to a buffer.
    fn copy_to_buffer(&self, range: BufferRange, layer: i32, level: i32, stride: i32);
    /// Whether this texture supports GPU-side linear buffer -> texture upload via
    /// [`Self::copy_from_buffer`] without a CPU round-trip. Must be cheap and safe
    /// to call from any thread.
    fn supports_copy_from_buffer(&self) -> bool {
        false
    }
    /// Copy linear texel data from a GPU buffer directly into `layer`/`level` of
    /// this texture with the given `row_stride` in bytes.
    fn copy_from_buffer(&self, _src: BufferRange, _layer: i32, _level: i32, _row_stride: i32) {}
    /// Create a view of this texture.
    #[must_use]
    fn create_view(&self, info: TextureCreateInfo, first_layer: i32, first_level: i32) -> Self
    where
        Self: Sized;
    /// Read texture data.
    fn get_data(&self) -> Vec<u8>;
    /// Read texture data for a specific layer/level.
    fn get_data_layer_level(&self, layer: i32, level: i32) -> Vec<u8>;
    /// Set texture data (taking ownership).
    fn set_data(&self, data: Vec<u8>);
    /// Whether this texture supports zero-copy GPU zero-clearing via
    /// [`Self::clear_zero`] (uncompressed, non-sparse, non-buffer images with
    /// `TRANSFER_DST` usage). Must be cheap and safe to call from any thread.
    fn supports_clear_zero(&self) -> bool {
        false
    }
    /// Clear all mip levels and layers of this texture to zero directly on the
    /// GPU without allocating a CPU buffer or staging upload. Returns `true` if
    /// cleared, or `false` if the caller must fall back to [`Self::set_data`].
    fn clear_zero(&self) -> bool {
        false
    }
    /// Set texture data from a borrowed slice (backends with a staging ring
    /// override this to upload directly without allocating a temporary `Vec`).
    fn set_data_slice(&self, data: &[u8]) {
        self.set_data(data.to_vec());
    }
    /// Set texture data for a specific layer/level.
    fn set_data_layer_level(&self, data: Vec<u8>, layer: i32, level: i32);
    /// Set texture data for a subregion.
    fn set_data_region(&self, data: Vec<u8>, layer: i32, level: i32, region: Rectangle<i32>);
    /// Bind on-demand sparse backing pages (if sparse) and upload a batch of
    /// `(layer, level, region, data)` subregions in one submission.
    fn upload_sparse_regions(&self, regions: Vec<(i32, i32, Rectangle<i32>, Vec<u8>)>) {
        for (layer, level, region, data) in regions {
            self.set_data_region(data, layer, level, region);
        }
    }
    /// Give back the memory of `(layer, level, region)` subregions that the guest no longer
    /// has mapped, once the GPU is done with it. They have to be the same ones that were
    /// passed to [`Self::upload_sparse_regions`]; others are ignored, and what they share
    /// with a region that is still there stays bound. Does nothing if not sparse.
    fn unbind_sparse_regions(&self, _regions: Vec<(i32, i32, Rectangle<i32>)>) {}
    /// Take the `(layer, level, region)` subregions that [`Self::upload_sparse_regions`]
    /// had no memory for since the last call, to upload them again.
    fn take_failed_sparse_regions(&self) -> Vec<(i32, i32, Rectangle<i32>)> {
        Vec::new()
    }
    /// Set buffer storage for buffer textures.
    fn set_storage(&self, buffer: BufferRange);
    /// Release this texture.
    fn release(&self);
}

/// Shader program.
///
/// Corresponds to C# `IProgram : IDisposable`.
pub trait Program: Send + Sync {
    /// Check the link status.
    fn check_program_link(&self, blocking: bool) -> ProgramLinkStatus;
    /// Get the compiled binary for caching.
    fn get_binary(&self) -> Vec<u8>;
    /// Optional tight per-binding maximum byte sizes statically accessed in
    /// set-0 uniform buffers (`0` or `>= 65536` means unbounded).
    fn ubo_used_sizes(&self) -> Option<&[u32]> {
        None
    }
    /// Non-zero per-workgroup byte stride when a compute shader spills
    /// workgroup shared memory to `SupportBuffer::shared_mem_scratch_addr` via
    /// `PhysicalStorageBufferAddresses` (for example when guest shared memory
    /// plus internal `Workgroup` helper variables exceed
    /// `maxComputeSharedMemorySize`).
    fn shared_mem_scratch_stride_bytes(&self) -> u64 {
        0
    }
    /// Pre-compile the backend compute pipeline (`VkPipeline`) during disk
    /// shader cache loading so first runtime dispatch incurs zero PSO stall.
    /// Default implementation is a no-op for graphics programs and backends
    /// that do not lazily compile compute pipelines.
    fn prewarm_compute_pipeline(&self) {}
    /// Background variant of [`Self::prewarm_compute_pipeline`] that uses a
    /// dedicated secondary `VkPipelineCache` so post-startup async pre-warming
    /// never contends on the driver's foreground pipeline-cache mutex with
    /// active rendering.
    fn prewarm_compute_pipeline_background(&self) {
        self.prewarm_compute_pipeline();
    }
    /// Pre-compile formatless graphics GPL shader libraries (`PRE_RASTERIZATION`
    /// and `FRAGMENT`) so first runtime draw incurs only fast-link overhead.
    fn prewarm_graphics_pipeline(&self, _samples: u32) {}
    /// Background variant of [`Self::prewarm_graphics_pipeline`] that yields to
    /// active foreground compiles.
    fn prewarm_graphics_pipeline_background(&self, samples: u32) {
        self.prewarm_graphics_pipeline(samples);
    }
    /// Access the concrete type for downcasting. The shader cache stores host
    /// programs type-erased as `dyn Program`; the draw path downcasts back to the
    /// renderer's concrete `Program` to bind it on the pipeline. Implementors
    /// return `self`.
    fn as_any(&self) -> &dyn core::any::Any;
}

/// Texture sampler.
///
/// Corresponds to C# `ISampler : IDisposable` (empty marker interface).
pub trait Sampler: Send + Sync {}

/// Result of [`BackendRenderer::report_counter_arc`].
pub enum ReportedCounter {
    /// Counter value is already known immediately (no deferred
    /// [`CounterEvent`] allocation or write-back sweep required).
    Ready(u64),
    /// Deferred counter event whose result will resolve asynchronously.
    Pending(Arc<dyn CounterEvent>),
}

/// Combined validity and readiness outcome returned by
/// [`CounterEvent::poll_if_valid`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CounterPollState {
    /// The counter is still valid and its GPU result has not resolved yet.
    Pending,
    /// The counter is valid and its GPU result has resolved to the value.
    Ready(u64),
    /// The counter has been marked invalid and should be discarded.
    Invalid,
}

/// Performance counter event.
///
/// Corresponds to C# `ICounterEvent : IDisposable`.
pub trait CounterEvent: Send + Sync {
    /// Whether this counter is invalid.
    fn invalid(&self) -> bool;
    /// Mark this counter as invalid.
    fn set_invalid(&self, value: bool);
    /// Reserve for host-side access.
    fn reserve_for_host_access(&self) -> bool;
    /// Flush the counter.
    fn flush(&self);
    /// The resolved counter value, if available (a non-consuming poll).
    ///
    /// Returns `Some(value)` once the GPU has produced the counter result, and
    /// `None` while it is still in flight. This is the poll equivalent of C#
    /// `ICounterEvent`'s `OnResult` callback: the GPU engine reads it after
    /// [`BackendRenderer::update_counters`] and writes
    /// the value back to guest memory. Backends without real query support
    /// return `None`.
    fn poll_result(&self) -> Option<u64>;
    /// Whether the backend guarantees host conditional rendering on this counter
    /// through [`Pipeline::begin_host_conditional_rendering_value`] and
    /// [`Pipeline::begin_host_conditional_rendering_event`], so a threaded
    /// command stream can queue the predicate without waiting for the render
    /// thread. Must be cheap and safe to call from any thread.
    fn supports_host_conditional_rendering(&self) -> bool {
        false
    }
    /// Optional downcast hook for backends that implement hardware conditional
    /// rendering (`VK_EXT_conditional_rendering`) from a type-erased `dyn CounterEvent`.
    fn as_any(&self) -> Option<&dyn std::any::Any> {
        None
    }
    /// Releases this counter handle, allowing pooled backends (such as
    /// `ThreadedRenderer`) to reclaim the `Arc` allocation in place when the
    /// caller holds the sole strong reference instead of freeing and
    /// reallocating on the next [`BackendRenderer::report_counter_arc`].
    fn recycle(self: Arc<Self>) {}

    /// Creates a lightweight sibling handle observing the same underlying
    /// pending counter result while keeping invalidation state (`invalid` /
    /// `set_invalid`) isolated per handle.
    ///
    /// Returns `None` if `self` is already invalid or the backend does not
    /// support pending counter sharing.
    fn share_pending(&self) -> Option<Arc<dyn CounterEvent>> {
        None
    }

    /// Combined validity and readiness poll in a single virtual dispatch.
    fn poll_if_valid(&self) -> CounterPollState {
        if self.invalid() {
            CounterPollState::Invalid
        } else if let Some(v) = self.poll_result() {
            CounterPollState::Ready(v)
        } else {
            CounterPollState::Pending
        }
    }
}

/// Windowing / presentation surface.
///
/// Corresponds to C# `IWindow`.
pub trait Window: Send + Sync {
    /// Associated texture type.
    type Texture: Texture;

    /// Present a texture to the screen.
    fn present(
        &self,
        texture: &Self::Texture,
        crop: ImageCrop,
        swap_buffers: Box<dyn FnOnce() + Send>,
    );
    /// Set the window size.
    fn set_size(&self, width: i32, height: i32);
    /// Change `VSync` mode.
    fn change_vsync_mode(&self, mode: VSyncMode);
    /// Set anti-aliasing method.
    fn set_anti_aliasing(&self, anti_aliasing: AntiAliasing);
    /// Set scaling filter type.
    fn set_scaling_filter(&self, filter_type: ScalingFilter);
    /// Set scaling filter level.
    fn set_scaling_filter_level(&self, level: f32);
    /// Set color space passthrough mode.
    fn set_color_space_passthrough(&self, enabled: bool);
}

/// Image array.
///
/// Corresponds to C# `IImageArray : IDisposable`.
pub trait ImageArray: Send + Sync {
    /// Associated texture type.
    type Texture: Texture;
    /// Bind images to array slots.
    fn set_images(&self, index: i32, images: &[&Self::Texture]);
    /// Empty array slots whose images are gone, so that shaders find nothing there. Indices
    /// outside of the array are ignored.
    fn clear_images(&self, _indices: &[i32]) {}
}

/// Texture array.
///
/// Corresponds to C# `ITextureArray : IDisposable`.
pub trait TextureArray: Send + Sync {
    /// Associated texture type.
    type Texture: Texture;
    /// Associated sampler type.
    type Sampler: Sampler;
    /// Bind samplers to array slots.
    fn set_samplers(&self, index: i32, samplers: &[&Self::Sampler]);
    /// Bind textures to array slots.
    fn set_textures(&self, index: i32, textures: &[&Self::Texture]);
    /// Bind samplers to arbitrary (non-contiguous) array slots in one call.
    fn set_samplers_sparse(&self, updates: &[(i32, &Self::Sampler)]) {
        for &(index, sampler) in updates {
            self.set_samplers(index, &[sampler]);
        }
    }
    /// Bind textures to arbitrary (non-contiguous) array slots in one call.
    fn set_textures_sparse(&self, updates: &[(i32, &Self::Texture)]) {
        for &(index, texture) in updates {
            self.set_textures(index, &[texture]);
        }
    }
    /// Remove the textures, but not the samplers, from array slots whose textures are gone,
    /// so that shaders find nothing there. Indices outside of the array are ignored.
    fn clear_textures(&self, _indices: &[i32]) {}
}

// ---------------------------------------------------------------------------
// Re-used configuration types (placeholders; full defs in ryujinx-common)
// ---------------------------------------------------------------------------

/// Graphics debug logging level.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum GraphicsDebugLevel {
    /// No debug output.
    None,
    /// Errors only.
    Error,
    /// Performance warnings.
    Slowdowns,
    /// All messages.
    All,
}

/// `VSync` mode.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum VSyncMode {
    /// `VSync` aligned to Switch cadence (FIFO/Mailbox).
    Switch,
    /// `VSync` disabled (Immediate/Unbounded).
    Unbounded,
}

pub use ryujinx_common::configuration::{AntiAliasing, ScalingFilter};
