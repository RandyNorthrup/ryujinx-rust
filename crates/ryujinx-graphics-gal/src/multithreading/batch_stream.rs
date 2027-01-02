// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! Zero-allocation batched command stream over [`RenderThread`].
//!
//! Accumulates hot-path GAL pipeline, buffer, texture, sync, and presentation
//! commands into a recycled [`CommandBatch`] with contiguous typed arenas so
//! steady-state draws perform zero per-command heap allocations and ship whole
//! batches (up to 256 commands or 256 KiB of inline buffer/texture bytes) across
//! the render-thread channel in one lock-free send.
//!
//! Nearly all commands come from one thread (`GPU.MainThread`), which appends them
//! without locking anything (see [`ProducerLock`]). There is still only one active
//! batch: a command from any other thread goes behind everything pushed before it.

#![allow(clippy::wildcard_imports)]

use std::cell::{Cell, RefCell, UnsafeCell};
use std::convert::Infallible;
use std::sync::atomic::{AtomicBool, AtomicU8, AtomicU32, AtomicU64, Ordering, fence};
use std::sync::{Arc, OnceLock};
use std::time::{Duration, Instant};

use crossbeam::queue::ArrayQueue;
use crossbeam::utils::{Backoff, CachePadded};
use parking_lot::{Condvar, Mutex};

use super::render_thread::{RenderBatch, RenderThread};
use super::threaded_resources::{ThreadedSampler, ThreadedTexture};
use crate::enums::*;
use crate::traits::*;
use crate::types::*;

/// Auto-flush threshold in commands per batch (~25-40 draws). Syncs, presents,
/// and synchronous calls flush earlier, so this only bounds uninterrupted runs.
const BATCH_CMD_FLUSH_THRESHOLD: usize = 256;
/// Command count at which a non-strict `CreateSync` flushes the active batch
/// immediately so `wait_sync_created` rarely needs to revoke `ProducerLock`.
const CREATE_SYNC_FLUSH_THRESHOLD: usize = 64;
/// Maximum uncompleted batches queued ahead of `gal-render` before producers
/// apply backpressure, preventing unbounded multi-frame lag without stalling
/// `GPU.MainThread` mid-frame inside `gal_draw`.
const MAX_IN_FLIGHT_BATCHES: u64 = 64;
/// In-flight batch watermark at which a backpressured producer resumes.
const BATCH_BACKPRESSURE_RESUME_IN_FLIGHT: u64 = 48;
/// Tighter uncompleted-batch cap while readbacks or guest sync waits are active
/// so readback submissions never queue behind 64 render batches and inflate
/// `wait_sync_created`.
const MAX_IN_FLIGHT_BATCHES_DURING_READBACK: u64 = 24;
/// In-flight batch watermark at which a backpressured producer resumes while
/// readbacks or guest sync waits are active.
const BATCH_BACKPRESSURE_RESUME_DURING_READBACK: u64 = 16;
/// Auto-flush threshold in inline upload bytes per batch.
const BATCH_BYTE_FLUSH_THRESHOLD: usize = 256 * 1024;
/// Maximum byte-arena capacity retained when recycling a batch (prevents one-off
/// multi-MiB texture uploads from pinning excessive slab memory, while keeping
/// steady-state 1080p NV12 video planes up to ~2.1 MiB + UBO slack resident
/// without per-frame OS zero-page fault churn).
const MAX_RECYCLED_BYTE_CAP: usize = 4 * 1024 * 1024;
/// Maximum number of frames queued ahead of the render thread before `present`
/// applies backpressure.
const MAX_QUEUED_PRESENTS: u64 = 2;
/// Tighter frame-in-flight cap while readbacks or sync waits are active, so a
/// readback submission never queues behind a full prior frame on the FIFO queue.
const MAX_QUEUED_PRESENTS_DURING_READBACK: u64 = 1;
/// Number of subsequent presents after readback or sync-wait activity during
/// which [`MAX_QUEUED_PRESENTS_DURING_READBACK`] stays engaged.
const READBACK_PRESENT_BACKPRESSURE_WINDOW: u64 = 4;
/// Number of recycled command batches held in the lock-free slab pool.
const RECYCLE_POOL_CAPACITY: usize = 32;
/// Uninterrupted pushes after which a thread becomes the producer of a stream.
const PRODUCER_STREAK: u32 = 64;
/// Minimum time between a producer losing that role and the next one getting it.
/// Taking the role away makes both threads wait for each other, and on Linux interrupts
/// every core that runs this process, so this bounds how often it happens.
const PRODUCER_COOLDOWN: Duration = Duration::from_micros(100);
/// Texture binds passed to the backend per call. More are split over several calls,
/// so that the borrowed list always fits on the stack.
const TEXTURE_BINDS_PER_CALL: usize = 32;

/// Slice descriptor (`start`, `len`) into one of [`CommandBatch`]'s typed arenas.
#[derive(Clone, Copy)]
pub struct ArenaSlice {
    pub start: u32,
    pub len: u32,
}

impl ArenaSlice {
    #[inline]
    fn new(start: usize, len: usize) -> Self {
        Self {
            start: u32::try_from(start).unwrap_or(u32::MAX),
            len: u32::try_from(len).unwrap_or(0),
        }
    }

    #[inline]
    const fn range(self) -> std::ops::Range<usize> {
        let s = self.start as usize;
        s..s + (self.len as usize)
    }
}

/// Sentinel `notify_idx` for [`RenderCmd::ReportCounter`] when no per-tag
/// [`ImmediateCounterQueue`] notifier is attached.
pub const NO_COUNTER_NOTIFY: u32 = u32::MAX;

/// Shared async counter slot populated on the render thread when
/// `report_counter` executes, allowing `report_counter` to return immediately
/// without a synchronous round-trip or an inner `Arc<CounterEvent>` allocation.
pub type AsyncCounterSlot<R> = Arc<OnceLock<<R as BackendRenderer>::CounterEvent>>;

/// Binding, texture, and sampler of one bind in [`RenderCmd::SetTexturesAndSamplers`].
type TextureBind<R> = (
    i32,
    Arc<<R as BackendRenderer>::Texture>,
    Option<Arc<<R as BackendRenderer>::Sampler>>,
);

/// Arguments for [`RenderCmd::SetBufferDataBatchOwned`], stored in
/// [`CommandBatch::owned_buf_batches`] to keep [`RenderCmd`] within 24 bytes.
pub struct OwnedBufBatchArgs {
    pub buffer: BufferHandle,
    pub bytes: Arc<Vec<u8>>,
    pub spans: ArenaSlice,
}

/// Receives the bytes of a [`RenderCmd::SnapshotBufferForReadback`].
type SnapshotFn = Box<dyn FnOnce(&[u8]) + Send>;

/// Whether the *big* variants of a [`RenderCmd`] can exist. Those have fields of type
/// [`Self::Big`], and would make every command in a batch as big as they are.
pub trait CmdForm {
    /// Type of a field of a big variant that holds a `T`.
    type Big<T>;

    /// Get what is in a field of a big variant.
    fn get<T>(field: Self::Big<T>) -> T;
}

/// Form of the commands in a batch: big variants cannot exist, and take no space. They
/// are in a [`RenderCmd::Boxed`] instead.
pub struct Packed;

impl CmdForm for Packed {
    type Big<T> = Infallible;

    #[inline]
    fn get<T>(field: Infallible) -> T {
        match field {}
    }
}

/// Form of the commands passed to [`BatchStream::push`]: all variants can exist.
pub struct Unpacked;

impl CmdForm for Unpacked {
    type Big<T> = T;

    #[inline]
    fn get<T>(field: T) -> T {
        field
    }
}

/// A [`BufferRange`] without the padding, which leaves room for other fields.
#[derive(Clone, Copy)]
pub struct PackedRange {
    /// Two halves of the handle, so that the alignment is only 4.
    handle: [u32; 2],
    offset: i32,
    size: i32,
    write: bool,
}

impl From<BufferRange> for PackedRange {
    #[inline]
    #[allow(clippy::cast_possible_truncation)]
    fn from(range: BufferRange) -> Self {
        let handle = range.handle.as_raw();
        Self {
            handle: [handle as u32, (handle >> 32) as u32],
            offset: range.offset,
            size: range.size,
            write: range.write,
        }
    }
}

impl From<PackedRange> for BufferRange {
    #[inline]
    fn from(range: PackedRange) -> Self {
        let [low, high] = range.handle.map(u64::from);
        let handle = BufferHandle::from_raw(low | (high << 32));
        Self::with_write(handle, range.offset, range.size, range.write)
    }
}

/// Arguments of a draw whose count is in a buffer.
#[derive(Clone, Copy)]
pub struct IndirectCountArgs {
    pub indirect_buffer: BufferRange,
    pub parameter_buffer: BufferRange,
    pub max_draw_count: i32,
    pub stride: i32,
}

/// Arguments of [`Pipeline::draw_texture`].
pub struct DrawTextureArgs<R: BackendRenderer + 'static> {
    pub texture: Arc<R::Texture>,
    pub sampler: Arc<R::Sampler>,
    pub src_region: Extents2DF,
    pub dst_region: Extents2DF,
}

/// Arguments of [`Pipeline::copy_buffer`].
#[derive(Clone, Copy)]
pub struct CopyBufferArgs {
    pub src: BufferHandle,
    pub dst: BufferHandle,
    pub src_offset: i32,
    pub dst_offset: i32,
    pub size: i32,
}

/// Typed command enum executed sequentially on the render thread.
///
/// A batch holds hundreds of these, so they have to stay small: at most 24 bytes. What
/// does not fit goes into an arena of the [`CommandBatch`] if it is used while drawing
/// (an [`ArenaSlice`] or a `u32` index then refers to it), and into a big variant (see
/// [`CmdForm`]) if it is rare.
pub enum RenderCmd<R: BackendRenderer + 'static, F: CmdForm = Packed> {
    // -- Draws & compute --
    Draw {
        vertex_count: i32,
        instance_count: i32,
        first_vertex: i32,
        first_instance: i32,
    },
    DrawIndexed {
        index_count: i32,
        instance_count: i32,
        first_index: i32,
        first_vertex: i32,
        first_instance: i32,
    },
    DrawIndirect(PackedRange),
    /// Index into [`CommandBatch::indirect_counts`].
    DrawIndirectCount(u32),
    DrawIndexedIndirect(PackedRange),
    /// Index into [`CommandBatch::indirect_counts`].
    DrawIndexedIndirectCount(u32),
    /// Index into [`CommandBatch::draw_textures`].
    DrawTexture(u32),
    DispatchCompute {
        groups_x: i32,
        groups_y: i32,
        groups_z: i32,
    },
    DispatchComputeIndirect(PackedRange),
    BeginIndependentComputeBatch,
    EndIndependentComputeBatch,

    // -- Clears & buffer operations --
    ClearRenderTargetColor {
        index: i32,
        layer: i32,
        layer_count: i32,
        component_mask: u32,
        /// Index into [`CommandBatch::colors`].
        color: u32,
    },
    ClearRenderTargetDepthStencil {
        layer: i32,
        layer_count: i32,
        depth_value: f32,
        depth_mask: bool,
        stencil_value: i32,
        stencil_mask: i32,
    },
    ClearBuffer {
        dest: BufferHandle,
        offset: i32,
        size: i32,
        value: u32,
    },
    /// Index into [`CommandBatch::buffer_copies`].
    CopyBuffer(u32),
    SetBufferData {
        buffer: BufferHandle,
        offset: i32,
        bytes: ArenaSlice,
    },
    SetBufferDataEngine {
        buffer: BufferHandle,
        offset: i32,
        bytes: ArenaSlice,
    },
    SetBufferDataCpuSync {
        buffer: BufferHandle,
        offset: i32,
        bytes: ArenaSlice,
    },
    SetBufferDataBatchCpuSync {
        buffer: BufferHandle,
        spans: ArenaSlice,
    },
    /// Index into [`CommandBatch::owned_buf_batches`] for zero-copy multi-span
    /// uploads from a shared `Arc<Vec<u8>>`.
    SetBufferDataBatchOwned(u32),
    SetBufferDataUboInline {
        buffer: BufferHandle,
        offset: i32,
        bytes: ArenaSlice,
    },
    DeleteBuffer(BufferHandle),

    // -- Program, render targets, resource bindings --
    SetProgram(Arc<R::Program>),
    /// Releases the render-thread-owned bound program on stream shutdown/drop.
    ClearBoundProgram,
    SetRenderTargets {
        colors: ArenaSlice,
        depth_stencil: Option<Arc<R::Texture>>,
    },
    SetImage {
        stage: ShaderStage,
        binding: i32,
        texture: Arc<R::Texture>,
    },
    SetImages {
        stage: ShaderStage,
        binds: ArenaSlice,
    },
    SetImageArray {
        stage: ShaderStage,
        binding: i32,
        array: Arc<R::ImageArray>,
    },
    SetImageArraySeparate {
        stage: ShaderStage,
        set_index: i32,
        array: Arc<R::ImageArray>,
    },
    SetTextureAndSampler {
        stage: ShaderStage,
        binding: i32,
        texture: Arc<R::Texture>,
        sampler: Option<Arc<R::Sampler>>,
    },
    SetTexturesAndSamplers {
        stage: ShaderStage,
        binds: ArenaSlice,
    },
    UnbindTexture {
        stage: ShaderStage,
        binding: i32,
    },
    SetTextureArray {
        stage: ShaderStage,
        binding: i32,
        array: Arc<R::TextureArray>,
    },
    SetTextureArraySeparate {
        stage: ShaderStage,
        set_index: i32,
        array: Arc<R::TextureArray>,
    },
    ImageArraySetImages {
        array: Arc<R::ImageArray>,
        index: i32,
        images: ArenaSlice,
    },
    ImageArrayClearImages {
        array: F::Big<Arc<R::ImageArray>>,
        indices: F::Big<Box<[i32]>>,
    },
    TextureArraySetSamplers {
        array: Arc<R::TextureArray>,
        index: i32,
        samplers: ArenaSlice,
    },
    TextureArraySetSamplersSparse {
        array: Arc<R::TextureArray>,
        updates: ArenaSlice,
    },
    TextureArraySetTextures {
        array: Arc<R::TextureArray>,
        index: i32,
        textures: ArenaSlice,
    },
    TextureArraySetTexturesSparse {
        array: Arc<R::TextureArray>,
        updates: ArenaSlice,
    },
    TextureArrayClearTextures {
        array: F::Big<Arc<R::TextureArray>>,
        indices: F::Big<Box<[i32]>>,
    },
    SetStorageBuffers(ArenaSlice),
    SetUniformBuffers(ArenaSlice),
    SetTransformFeedbackBuffers(ArenaSlice),
    SetIndexBuffer {
        buffer: PackedRange,
        index_type: IndexType,
    },
    SetVertexAttribs(ArenaSlice),
    SetVertexBuffers(ArenaSlice),

    // -- Fixed-function pipeline state --
    SetPrimitiveTopology(PrimitiveTopology),
    SetBlendState {
        index: i32,
        /// Index into [`CommandBatch::blends`].
        blend: u32,
    },
    SetBlendStateAdvanced(AdvancedBlendDescriptor),
    SetDepthBias {
        enables: PolygonModeMask,
        factor: f32,
        units: f32,
        clamp: f32,
    },
    SetDepthClamp(bool),
    SetDepthMode(DepthMode),
    SetDepthTest(DepthTestDescriptor),
    SetFaceCulling {
        enable: bool,
        face: Face,
    },
    SetFrontFace(FrontFace),
    SetAlphaTest {
        enable: bool,
        reference: f32,
        op: CompareOp,
    },
    SetLineParameters {
        width: f32,
        smooth: bool,
    },
    SetLogicOpState {
        enable: bool,
        op: LogicalOp,
    },
    SetMultisampleState(MultisampleDescriptor),
    SetPatchParameters {
        vertices: i32,
        outer: ArenaSlice,
        inner: ArenaSlice,
    },
    SetPointParameters {
        size: f32,
        is_program_point_size: bool,
        enable_point_sprite: bool,
        origin: Origin,
    },
    SetPolygonMode {
        front_mode: PolygonMode,
        back_mode: PolygonMode,
    },
    SetPrimitiveRestart {
        enable: bool,
        index: i32,
    },
    SetRasterizerDiscard(bool),
    SetRenderTargetColorMasks(ArenaSlice),
    SetScissors(ArenaSlice),
    /// Index into [`CommandBatch::stencil_tests`].
    SetStencilTest(u32),
    SetUserClipDistance {
        index: i32,
        enable_clip: bool,
    },
    SetViewports(ArenaSlice),

    // -- Barriers, transform feedback, conditional rendering --
    Barrier,
    CommandBufferBarrier,
    TextureBarrier,
    TextureBarrierTiled,
    PublishBufferWrites,
    InvalidateShaderDataCache,
    BeginTransformFeedback(PrimitiveTopology),
    EndTransformFeedback,
    BeginHostConditionalRenderingValue {
        value: AsyncCounterSlot<R>,
        compare: u64,
        is_equal: bool,
    },
    BeginHostConditionalRenderingEvent {
        value: AsyncCounterSlot<R>,
        compare: AsyncCounterSlot<R>,
        is_equal: bool,
    },
    EndHostConditionalRendering,

    // -- Sync, counters, presentation --
    CreateSync {
        id: u64,
        strict: bool,
    },
    SnapshotBufferForReadback {
        handle: F::Big<BufferHandle>,
        offset: F::Big<usize>,
        size: F::Big<usize>,
        sync_id: F::Big<u64>,
        on_retire: F::Big<SnapshotFn>,
    },
    UpdateCounters,
    PreFrame,
    ResetCounter(CounterType),
    ReportCounter {
        slot: AsyncCounterSlot<R>,
        counter_type: CounterType,
        divisor: f32,
        host_reserved: bool,
        notify_idx: u32,
    },
    CounterSetInvalid {
        slot: AsyncCounterSlot<R>,
        value: bool,
    },
    Present {
        texture: F::Big<Arc<R::Texture>>,
        crop: F::Big<ImageCrop>,
        swap_buffers: F::Big<Box<dyn FnOnce() + Send>>,
        seq: F::Big<u64>,
    },

    // -- Texture operations & deferred backend drops --
    TextureSetData {
        texture: F::Big<Arc<R::Texture>>,
        data: F::Big<Vec<u8>>,
    },
    TextureSetDataSlice {
        texture: Arc<R::Texture>,
        bytes: ArenaSlice,
    },
    TextureClearZero(Arc<R::Texture>),
    TextureCopyTo {
        src: F::Big<Arc<R::Texture>>,
        dst: F::Big<Arc<R::Texture>>,
        first_layer: F::Big<i32>,
        first_level: F::Big<i32>,
    },
    TextureCopyToLayer {
        src: F::Big<Arc<R::Texture>>,
        dst: F::Big<Arc<R::Texture>>,
        src_layer: F::Big<i32>,
        dst_layer: F::Big<i32>,
        src_level: F::Big<i32>,
        dst_level: F::Big<i32>,
    },
    TextureCopyToRegion {
        src: F::Big<Arc<R::Texture>>,
        dst: F::Big<Arc<R::Texture>>,
        src_region: F::Big<Extents2D>,
        dst_region: F::Big<Extents2D>,
        linear_filter: F::Big<bool>,
    },
    TextureCopyToRegionSrgbToLinear {
        src: F::Big<Arc<R::Texture>>,
        dst: F::Big<Arc<R::Texture>>,
        src_region: F::Big<Extents2D>,
        dst_region: F::Big<Extents2D>,
        linear_filter: F::Big<bool>,
    },
    TextureCopyToBuffer {
        src: F::Big<Arc<R::Texture>>,
        range: F::Big<BufferRange>,
        layer: F::Big<i32>,
        level: F::Big<i32>,
        stride: F::Big<i32>,
    },
    TextureCopyFromBuffer {
        dst: F::Big<Arc<R::Texture>>,
        src: F::Big<BufferRange>,
        layer: F::Big<i32>,
        level: F::Big<i32>,
        row_stride: F::Big<i32>,
    },
    TextureSetStorage {
        texture: F::Big<Arc<R::Texture>>,
        buffer: F::Big<BufferRange>,
    },
    TextureRelease(Arc<R::Texture>),
    DropTexture(Arc<R::Texture>),
    DropSampler(Arc<R::Sampler>),
    DropProgram(Arc<R::Program>),
    DropCounter(AsyncCounterSlot<R>),
    DropImageArray(Arc<R::ImageArray>),
    DropTextureArray(Arc<R::TextureArray>),

    // -- Fallback for infrequent commands --
    Custom(Box<dyn FnOnce(&mut R) + Send>),
    /// Any command that does not fit into a batch.
    Boxed(Box<RenderCmd<R, Unpacked>>),
}

impl<R: BackendRenderer + 'static> RenderCmd<R, Unpacked> {
    /// Convert the command to the form that batches hold.
    #[inline]
    fn pack(self) -> RenderCmd<R> {
        match self {
            Self::DeleteBuffer(buffer) => RenderCmd::DeleteBuffer(buffer),
            Self::UpdateCounters => RenderCmd::UpdateCounters,
            Self::PreFrame => RenderCmd::PreFrame,
            Self::ResetCounter(counter_type) => RenderCmd::ResetCounter(counter_type),
            Self::ReportCounter {
                slot,
                counter_type,
                divisor,
                host_reserved,
                notify_idx,
            } => RenderCmd::ReportCounter {
                slot,
                counter_type,
                divisor,
                host_reserved,
                notify_idx,
            },
            Self::CounterSetInvalid { slot, value } => RenderCmd::CounterSetInvalid { slot, value },
            Self::TextureClearZero(texture) => RenderCmd::TextureClearZero(texture),
            Self::TextureRelease(texture) => RenderCmd::TextureRelease(texture),
            Self::DropTexture(texture) => RenderCmd::DropTexture(texture),
            Self::DropSampler(sampler) => RenderCmd::DropSampler(sampler),
            Self::DropProgram(program) => RenderCmd::DropProgram(program),
            Self::DropCounter(slot) => RenderCmd::DropCounter(slot),
            Self::DropImageArray(array) => RenderCmd::DropImageArray(array),
            Self::DropTextureArray(array) => RenderCmd::DropTextureArray(array),
            // Has to be done for the big ones. It works for all others too, but they
            // should rather be passed to `BatchStream::push_packed`, or listed above.
            other => RenderCmd::Boxed(Box::new(other)),
        }
    }
}

/// A reusable slab of batched GAL commands and their inline slice arenas.
pub struct CommandBatch<R: BackendRenderer + 'static> {
    pub cmds: Vec<RenderCmd<R>>,
    pub bytes: Vec<u8>,
    pub buf_spans: Vec<(i32, ArenaSlice)>,
    pub owned_buf_batches: Vec<OwnedBufBatchArgs>,
    pub owned_buf_spans: Vec<(i32, u32, u32)>,
    /// Total upload span bytes queued in [`Self::owned_buf_batches`], counted
    /// toward [`BATCH_BYTE_FLUSH_THRESHOLD`] so multi-MiB owned uploads flush
    /// promptly and recycle their `Arc<Vec<u8>>` backing buffers.
    owned_buf_bytes: usize,
    pub buf_assigns: Vec<BufferAssignment>,
    pub vb_descs: Vec<VertexBufferDescriptor>,
    pub va_descs: Vec<VertexAttribDescriptor>,
    pub scissors: Vec<Rectangle<i32>>,
    pub viewports: Vec<Viewport>,
    pub color_masks: Vec<u32>,
    pub buf_ranges: Vec<BufferRange>,
    pub rt_colors: Vec<Option<Arc<R::Texture>>>,
    pub textures: Vec<Arc<R::Texture>>,
    pub samplers: Vec<Arc<R::Sampler>>,
    pub sparse_textures: Vec<(i32, Arc<R::Texture>)>,
    pub sparse_samplers: Vec<(i32, Arc<R::Sampler>)>,
    pub texture_binds: Vec<TextureBind<R>>,
    pub f32s: Vec<f32>,
    pub indirect_counts: Vec<IndirectCountArgs>,
    pub draw_textures: Vec<DrawTextureArgs<R>>,
    pub colors: Vec<ColorF>,
    pub buffer_copies: Vec<CopyBufferArgs>,
    pub blends: Vec<BlendDescriptor>,
    pub stencil_tests: Vec<StencilTestDescriptor>,
    /// Deduplicated per-batch [`ImmediateCounterQueue`] targets referenced by
    /// [`Self::counter_notifies`].
    pub counter_notify_targets: Vec<Arc<ImmediateCounterQueue>>,
    /// Per-`ReportCounter` `(tag, target_idx)` immediate-ready notification records.
    pub counter_notifies: Vec<(u64, u16)>,
    /// Whether this batch contains at least one readback snapshot command so a
    /// subsequent non-strict `CreateSync` still ships immediately.
    has_readback_snapshot: bool,
    /// Stream to signal and recycle into. Set only while the batch is in flight:
    /// a pooled batch holding it would form a reference cycle with the pool.
    shared: Option<Arc<StreamShared<R>>>,
}

/// Add `item` to `arena`, and return its index.
#[inline]
fn push_item<T>(arena: &mut Vec<T>, item: T) -> u32 {
    let index = u32::try_from(arena.len()).unwrap_or(u32::MAX);
    arena.push(item);
    index
}

/// Invoke `f` with borrowed references to every `Arc` in `items`, without
/// allocating for the short runs array updates are made of.
fn with_refs<T>(items: &[Arc<T>], f: impl FnOnce(&[&T])) {
    const INLINE: usize = 16;
    let Some(last) = items.last() else {
        return;
    };
    if items.len() <= INLINE {
        let refs: [&T; INLINE] =
            std::array::from_fn(|i| items.get(i).map_or(&**last, |item| &**item));
        f(&refs[..items.len()]);
    } else {
        let refs: Vec<&T> = items.iter().map(AsRef::as_ref).collect();
        f(&refs);
    }
}

/// Invoke `f` with borrowed `(slot_idx, &T)` pairs for every entry in `items`,
/// avoiding heap allocation for small sparse updates.
fn with_sparse_refs<T>(items: &[(i32, Arc<T>)], f: impl FnOnce(&[(i32, &T)])) {
    const INLINE: usize = 32;
    let Some((last_idx, last_item)) = items.last() else {
        return;
    };
    if items.len() <= INLINE {
        let refs: [(i32, &T); INLINE] = std::array::from_fn(|i| {
            items
                .get(i)
                .map_or((*last_idx, &**last_item), |(idx, item)| (*idx, &**item))
        });
        f(&refs[..items.len()]);
    } else {
        let refs: Vec<(i32, &T)> = items.iter().map(|(idx, item)| (*idx, &**item)).collect();
        f(&refs);
    }
}

/// Kind of contiguous or overlapping same-buffer upload coalesced by
/// `CommandBatch::execute`.
#[derive(Clone, Copy, PartialEq, Eq)]
enum CoalesceUploadKind {
    Default,
    UboInline,
    Engine,
}

impl CoalesceUploadKind {
    #[inline]
    fn peek<R: BackendRenderer + 'static>(
        self,
        cmd: Option<&RenderCmd<R>>,
        target_buf: BufferHandle,
    ) -> Option<(i32, ArenaSlice)> {
        match (self, cmd) {
            (
                Self::Default,
                Some(&RenderCmd::SetBufferData {
                    buffer,
                    offset,
                    bytes,
                }),
            )
            | (
                Self::UboInline,
                Some(&RenderCmd::SetBufferDataUboInline {
                    buffer,
                    offset,
                    bytes,
                }),
            )
            | (
                Self::Engine,
                Some(&RenderCmd::SetBufferDataEngine {
                    buffer,
                    offset,
                    bytes,
                }),
            ) if buffer == target_buf => Some((offset, bytes)),
            _ => None,
        }
    }

    #[inline]
    fn dispatch<R: BackendRenderer + 'static>(
        self,
        r: &R,
        buffer: BufferHandle,
        offset: i32,
        data: &[u8],
    ) {
        match self {
            Self::Default => r.set_buffer_data(buffer, offset, data),
            Self::UboInline => r.set_buffer_data_ubo_inline(buffer, offset, data),
            Self::Engine => r.set_buffer_data_engine(buffer, offset, data),
        }
    }
}

/// Merge touching or overlapping consecutive same-buffer uploads in exact stream
/// order into a bounded stack scratch buffer so later writes overwrite earlier
/// ones without crossing any intervening command or gap.
#[inline(never)]
fn coalesce_overlapping_upload<R: BackendRenderer + 'static>(
    arena_bytes: &[u8],
    iter: &mut std::iter::Peekable<std::vec::Drain<'_, RenderCmd<R>>>,
    r: &R,
    kind: CoalesceUploadKind,
    first: (BufferHandle, usize, &[u8]),
) {
    const MAX_OVERLAP_STACK_BYTES: usize = 4_096;
    let (buffer, first_off, first_slice) = first;
    let mut scratch = [0u8; MAX_OVERLAP_STACK_BYTES];
    let mut cur_off = first_off;
    let mut cur_len = first_slice.len();
    scratch[..cur_len].copy_from_slice(first_slice);

    while let Some((next_off_i32, next_bytes)) = kind.peek(iter.peek(), buffer) {
        let Ok(next_off) = usize::try_from(next_off_i32) else {
            break;
        };
        let next_len = next_bytes.len as usize;
        if next_len == 0 {
            break;
        }
        let Some(next_end) = next_off.checked_add(next_len) else {
            break;
        };
        let cur_end = cur_off + cur_len;
        if next_off > cur_end || next_end < cur_off {
            break;
        }
        let union_start = cur_off.min(next_off);
        let union_end = cur_end.max(next_end);
        let union_len = union_end - union_start;
        if union_len > MAX_OVERLAP_STACK_BYTES || i32::try_from(union_start).is_err() {
            break;
        }
        let _ = iter.next();
        if union_start < cur_off {
            let shift = cur_off - union_start;
            scratch.copy_within(0..cur_len, shift);
            cur_off = union_start;
        }
        let rel = next_off - cur_off;
        scratch[rel..rel + next_len].copy_from_slice(&arena_bytes[next_bytes.range()]);
        cur_len = union_len;
    }
    let dst_off = i32::try_from(cur_off).unwrap_or(0);
    kind.dispatch(r, buffer, dst_off, &scratch[..cur_len]);
}

/// Coalesce consecutive same-buffer `SetBufferData`, `SetBufferDataUboInline`,
/// or `SetBufferDataEngine` commands with zero copies when contiguous in both the
/// destination buffer and byte arena (or when a later write completely
/// supersedes the earlier one), falling back to bounded stack merging for
/// touching/overlapping ranges.
fn coalesce_and_dispatch_upload<R: BackendRenderer + 'static>(
    arena_bytes: &[u8],
    iter: &mut std::iter::Peekable<std::vec::Drain<'_, RenderCmd<R>>>,
    r: &R,
    kind: CoalesceUploadKind,
    first: (BufferHandle, i32, ArenaSlice),
) {
    const MAX_CONTIG_BYTES: usize = 65_536;
    const MAX_OVERLAP_STACK_BYTES: usize = 4_096;
    let (buffer, offset, bytes) = first;
    let Ok(mut cur_off) = usize::try_from(offset) else {
        kind.dispatch(r, buffer, offset, &arena_bytes[bytes.range()]);
        return;
    };
    let mut cur_len = bytes.len as usize;
    if cur_len == 0 {
        kind.dispatch(r, buffer, offset, &arena_bytes[bytes.range()]);
        return;
    }
    let mut bytes_start = bytes.start as usize;
    let mut cur_end = cur_off.saturating_add(cur_len);

    while let Some((next_off_i32, next_bytes)) = kind.peek(iter.peek(), buffer) {
        let Ok(next_off) = usize::try_from(next_off_i32) else {
            break;
        };
        let next_len = next_bytes.len as usize;
        if next_len == 0 {
            break;
        }
        let Some(next_end) = next_off.checked_add(next_len) else {
            break;
        };
        let bytes_end = bytes_start + cur_len;
        if next_off == cur_end
            && next_bytes.start as usize == bytes_end
            && cur_len.saturating_add(next_len) <= MAX_CONTIG_BYTES
        {
            let _ = iter.next();
            cur_len += next_len;
            cur_end = next_end;
            continue;
        }
        if next_off <= cur_off && next_end >= cur_end {
            let _ = iter.next();
            cur_off = next_off;
            cur_len = next_len;
            cur_end = next_end;
            bytes_start = next_bytes.start as usize;
            continue;
        }
        let union_start = cur_off.min(next_off);
        let union_end = cur_end.max(next_end);
        if next_off <= cur_end
            && next_end >= cur_off
            && union_end.saturating_sub(union_start) <= MAX_OVERLAP_STACK_BYTES
            && i32::try_from(union_start).is_ok()
        {
            coalesce_overlapping_upload(
                arena_bytes,
                iter,
                r,
                kind,
                (buffer, cur_off, &arena_bytes[bytes_start..bytes_end]),
            );
            return;
        }
        break;
    }
    let dst_off = i32::try_from(cur_off).unwrap_or(offset);
    kind.dispatch(
        r,
        buffer,
        dst_off,
        &arena_bytes[bytes_start..bytes_start + cur_len],
    );
}

/// Invoke `bind` with borrowed references to all of `binds`, in order and without
/// allocating. More than [`TEXTURE_BINDS_PER_CALL`] take several calls.
#[allow(clippy::type_complexity)]
fn bind_textures<R: BackendRenderer + 'static>(
    binds: &[TextureBind<R>],
    mut bind: impl FnMut(&[(i32, &R::Texture, Option<&R::Sampler>)]),
) {
    for chunk in binds.chunks(TEXTURE_BINDS_PER_CALL) {
        let first = &chunk[0];
        let refs = std::array::from_fn::<_, TEXTURE_BINDS_PER_CALL, _>(|i| {
            let (binding, texture, sampler) = chunk.get(i).unwrap_or(first);
            (*binding, &**texture, sampler.as_deref())
        });
        bind(&refs[..chunk.len()]);
    }
}

impl<R: BackendRenderer + 'static> CommandBatch<R> {
    fn new() -> Self {
        Self {
            cmds: Vec::with_capacity(BATCH_CMD_FLUSH_THRESHOLD + 8),
            bytes: Vec::new(),
            buf_spans: Vec::new(),
            owned_buf_batches: Vec::new(),
            owned_buf_spans: Vec::new(),
            owned_buf_bytes: 0,
            buf_assigns: Vec::new(),
            vb_descs: Vec::new(),
            va_descs: Vec::new(),
            scissors: Vec::new(),
            viewports: Vec::new(),
            color_masks: Vec::new(),
            buf_ranges: Vec::new(),
            rt_colors: Vec::new(),
            textures: Vec::new(),
            samplers: Vec::new(),
            sparse_textures: Vec::new(),
            sparse_samplers: Vec::new(),
            texture_binds: Vec::new(),
            f32s: Vec::new(),
            indirect_counts: Vec::new(),
            draw_textures: Vec::new(),
            colors: Vec::new(),
            buffer_copies: Vec::new(),
            blends: Vec::new(),
            stencil_tests: Vec::new(),
            counter_notify_targets: Vec::new(),
            counter_notifies: Vec::new(),
            has_readback_snapshot: false,
            shared: None,
        }
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.cmds.is_empty()
    }

    #[inline]
    pub fn should_flush(&self) -> bool {
        self.cmds.len() >= BATCH_CMD_FLUSH_THRESHOLD
            || self.bytes.len().saturating_add(self.owned_buf_bytes) >= BATCH_BYTE_FLUSH_THRESHOLD
    }

    /// Faster variant of [`Self::should_flush`] for commands that never append
    /// inline bytes to [`Self::bytes`].
    #[inline]
    pub fn should_flush_cmds(&self) -> bool {
        self.cmds.len() >= BATCH_CMD_FLUSH_THRESHOLD
    }

    /// Mark that this batch contains at least one readback snapshot command so
    /// a subsequent `CreateSync` ships the batch immediately even when non-strict.
    #[inline]
    pub const fn mark_readback_snapshot(&mut self) {
        self.has_readback_snapshot = true;
    }

    /// Whether this batch contains a queued readback snapshot command.
    #[inline]
    #[must_use]
    pub const fn has_readback_snapshot(&self) -> bool {
        self.has_readback_snapshot
    }

    #[inline]
    pub(crate) fn push_bytes(&mut self, data: &[u8]) -> ArenaSlice {
        let start = self.bytes.len();
        self.bytes.extend_from_slice(data);
        ArenaSlice::new(start, data.len())
    }

    #[inline]
    pub(crate) fn push_buf_spans(&mut self, spans: &[(i32, &[u8])]) -> ArenaSlice {
        let start = self.buf_spans.len();
        for &(offset, data) in spans {
            let slice = self.push_bytes(data);
            self.buf_spans.push((offset, slice));
        }
        ArenaSlice::new(start, spans.len())
    }

    #[inline]
    pub(crate) fn push_owned_buf_batch(
        &mut self,
        buffer: BufferHandle,
        bytes: Arc<Vec<u8>>,
        spans: &[(i32, u32, u32)],
    ) -> u32 {
        let start = self.owned_buf_spans.len();
        self.owned_buf_spans.extend_from_slice(spans);
        let span_bytes = spans
            .iter()
            .fold(0usize, |acc, &(_, _, len)| acc.saturating_add(len as usize));
        self.owned_buf_bytes = self.owned_buf_bytes.saturating_add(span_bytes);
        let span_slice = ArenaSlice::new(start, spans.len());
        push_item(
            &mut self.owned_buf_batches,
            OwnedBufBatchArgs {
                buffer,
                bytes,
                spans: span_slice,
            },
        )
    }

    #[inline]
    #[allow(dead_code)]
    pub(crate) fn push_buf_assigns(&mut self, data: &[BufferAssignment]) -> ArenaSlice {
        let start = self.buf_assigns.len();
        self.buf_assigns.extend_from_slice(data);
        ArenaSlice::new(start, data.len())
    }

    #[inline]
    pub(crate) fn push_vb_descs(&mut self, data: &[VertexBufferDescriptor]) -> ArenaSlice {
        let start = self.vb_descs.len();
        self.vb_descs.extend_from_slice(data);
        ArenaSlice::new(start, data.len())
    }

    #[inline]
    pub(crate) fn push_va_descs(&mut self, data: &[VertexAttribDescriptor]) -> ArenaSlice {
        let start = self.va_descs.len();
        self.va_descs.extend_from_slice(data);
        ArenaSlice::new(start, data.len())
    }

    #[inline]
    pub(crate) fn push_scissors(&mut self, data: &[Rectangle<i32>]) -> ArenaSlice {
        let start = self.scissors.len();
        self.scissors.extend_from_slice(data);
        ArenaSlice::new(start, data.len())
    }

    #[inline]
    pub(crate) fn push_viewports(&mut self, data: &[Viewport]) -> ArenaSlice {
        let start = self.viewports.len();
        self.viewports.extend_from_slice(data);
        ArenaSlice::new(start, data.len())
    }

    #[inline]
    pub(crate) fn push_color_masks(&mut self, data: &[u32]) -> ArenaSlice {
        let start = self.color_masks.len();
        self.color_masks.extend_from_slice(data);
        ArenaSlice::new(start, data.len())
    }

    #[inline]
    pub(crate) fn push_buf_ranges(&mut self, data: &[BufferRange]) -> ArenaSlice {
        let start = self.buf_ranges.len();
        self.buf_ranges.extend_from_slice(data);
        ArenaSlice::new(start, data.len())
    }

    #[inline]
    pub(crate) fn push_f32s(&mut self, data: &[f32]) -> ArenaSlice {
        let start = self.f32s.len();
        self.f32s.extend_from_slice(data);
        ArenaSlice::new(start, data.len())
    }

    #[inline]
    pub(crate) fn push_rt_colors(&mut self, colors: &[Option<&ThreadedTexture<R>>]) -> ArenaSlice {
        let start = self.rt_colors.len();
        self.rt_colors.extend(
            colors
                .iter()
                .map(|slot| slot.map(|t| Arc::clone(t.inner()))),
        );
        ArenaSlice::new(start, colors.len())
    }

    #[inline]
    pub(crate) fn push_textures<'a>(
        &mut self,
        textures: impl ExactSizeIterator<Item = &'a Arc<R::Texture>>,
    ) -> ArenaSlice {
        let slice = ArenaSlice::new(self.textures.len(), textures.len());
        self.textures.extend(textures.map(Arc::clone));
        slice
    }

    #[inline]
    pub(crate) fn push_samplers<'a>(
        &mut self,
        samplers: impl ExactSizeIterator<Item = &'a Arc<R::Sampler>>,
    ) -> ArenaSlice {
        let slice = ArenaSlice::new(self.samplers.len(), samplers.len());
        self.samplers.extend(samplers.map(Arc::clone));
        slice
    }

    #[inline]
    pub(crate) fn push_sparse_textures<'a>(
        &mut self,
        updates: impl ExactSizeIterator<Item = (i32, &'a Arc<R::Texture>)>,
    ) -> ArenaSlice {
        let slice = ArenaSlice::new(self.sparse_textures.len(), updates.len());
        self.sparse_textures
            .extend(updates.map(|(idx, tex)| (idx, Arc::clone(tex))));
        slice
    }

    #[inline]
    pub(crate) fn push_sparse_samplers<'a>(
        &mut self,
        updates: impl ExactSizeIterator<Item = (i32, &'a Arc<R::Sampler>)>,
    ) -> ArenaSlice {
        let slice = ArenaSlice::new(self.sparse_samplers.len(), updates.len());
        self.sparse_samplers
            .extend(updates.map(|(idx, samp)| (idx, Arc::clone(samp))));
        slice
    }

    #[inline]
    #[allow(dead_code)]
    pub(crate) fn push_texture_binds(
        &mut self,
        binds: impl ExactSizeIterator<Item = TextureBind<R>>,
    ) -> ArenaSlice {
        let slice = ArenaSlice::new(self.texture_binds.len(), binds.len());
        self.texture_binds.extend(binds);
        slice
    }

    #[inline]
    pub(crate) fn push_indirect_count(&mut self, args: IndirectCountArgs) -> u32 {
        push_item(&mut self.indirect_counts, args)
    }

    #[inline]
    pub(crate) fn push_draw_texture(&mut self, args: DrawTextureArgs<R>) -> u32 {
        push_item(&mut self.draw_textures, args)
    }

    #[inline]
    pub(crate) fn push_color(&mut self, color: ColorF) -> u32 {
        push_item(&mut self.colors, color)
    }

    #[inline]
    pub(crate) fn push_buffer_copy(&mut self, args: CopyBufferArgs) -> u32 {
        push_item(&mut self.buffer_copies, args)
    }

    #[inline]
    pub(crate) fn push_blend(&mut self, blend: BlendDescriptor) -> u32 {
        push_item(&mut self.blends, blend)
    }

    #[inline]
    pub(crate) fn push_counter_notify(
        &mut self,
        tag: u64,
        target: &Arc<ImmediateCounterQueue>,
    ) -> u32 {
        let target_idx = self
            .counter_notify_targets
            .iter()
            .position(|existing| Arc::ptr_eq(existing, target))
            .unwrap_or_else(|| {
                let idx = self.counter_notify_targets.len();
                self.counter_notify_targets.push(Arc::clone(target));
                idx
            });
        let Ok(target_u16) = u16::try_from(target_idx) else {
            return NO_COUNTER_NOTIFY;
        };
        push_item(&mut self.counter_notifies, (tag, target_u16))
    }

    #[inline]
    pub(crate) fn push_cpu_sync_with(
        &mut self,
        buffer: BufferHandle,
        max_spans: usize,
        fill: &mut dyn FnMut(&mut CpuSyncStaging<'_>, &mut [CpuSyncSpan]) -> usize,
    ) {
        if max_spans == 0 {
            return;
        }
        let mut stack_spans: [CpuSyncSpan; 32] = [(0, 0, 0); 32];
        let mut heap_spans: Vec<CpuSyncSpan> = Vec::new();
        let out_spans: &mut [CpuSyncSpan] = if max_spans <= stack_spans.len() {
            &mut stack_spans[..max_spans]
        } else {
            heap_spans.resize(max_spans, (0, 0, 0));
            &mut heap_spans
        };
        let mut staging = CpuSyncStaging::new(&mut self.bytes);
        let count = fill(&mut staging, out_spans).min(max_spans);
        let (base, committed) = staging.finish();
        if count == 0 || committed == 0 {
            return;
        }
        if count == 1 {
            let (offset, rel, len) = out_spans[0];
            self.cmds.push(RenderCmd::SetBufferDataCpuSync {
                buffer,
                offset,
                bytes: ArenaSlice::new(base + rel, len),
            });
        } else {
            let span_start = self.buf_spans.len();
            for &(offset, rel, len) in &out_spans[..count] {
                self.buf_spans
                    .push((offset, ArenaSlice::new(base + rel, len)));
            }
            self.cmds.push(RenderCmd::SetBufferDataBatchCpuSync {
                buffer,
                spans: ArenaSlice::new(span_start, count),
            });
        }
    }

    /// Stage an inline uniform buffer update directly into `self.bytes` via
    /// `write_fn` with zero intermediate allocation or copy.
    #[inline]
    pub(crate) fn push_ubo_inline_with(
        &mut self,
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
        let start = self.bytes.len();
        self.bytes.resize(start + size, 0);
        write_fn(&mut self.bytes[start..start + size]);
        self.cmds.push(RenderCmd::SetBufferDataUboInline {
            buffer,
            offset: offset_i32,
            bytes: ArenaSlice::new(start, size),
        });
    }

    #[inline]
    pub(crate) fn push_stencil_test(&mut self, stencil_test: StencilTestDescriptor) -> u32 {
        push_item(&mut self.stencil_tests, stencil_test)
    }

    fn clear(&mut self) {
        self.cmds.clear();
        self.bytes.clear();
        if self.bytes.capacity() > MAX_RECYCLED_BYTE_CAP {
            self.bytes.shrink_to(MAX_RECYCLED_BYTE_CAP);
        }
        self.buf_spans.clear();
        self.owned_buf_batches.clear();
        self.owned_buf_spans.clear();
        self.owned_buf_bytes = 0;
        self.buf_assigns.clear();
        self.vb_descs.clear();
        self.va_descs.clear();
        self.scissors.clear();
        self.viewports.clear();
        self.color_masks.clear();
        self.buf_ranges.clear();
        self.rt_colors.clear();
        self.textures.clear();
        self.samplers.clear();
        self.sparse_textures.clear();
        self.sparse_samplers.clear();
        self.texture_binds.clear();
        self.f32s.clear();
        self.indirect_counts.clear();
        self.draw_textures.clear();
        self.colors.clear();
        self.buffer_copies.clear();
        self.blends.clear();
        self.stencil_tests.clear();
        self.counter_notify_targets.clear();
        self.counter_notifies.clear();
        self.has_readback_snapshot = false;
    }

    // The allocation of the drained list is kept.
    #[allow(clippy::iter_with_drain)]
    fn execute(&mut self, r: &mut R, shared: &StreamShared<R>) {
        const COALESCE_MAX: usize = 32;
        let mut cmds = std::mem::take(&mut self.cmds);
        let mut saw_immediate_mask = 0u8;
        let mut iter = cmds.drain(..).peekable();
        while let Some(cmd) = iter.next() {
            if let RenderCmd::SetBufferDataCpuSync {
                buffer,
                offset,
                bytes,
            } = cmd
            {
                let first_slice = &self.bytes[bytes.range()];
                let mut prev_end = usize::try_from(offset)
                    .unwrap_or(0)
                    .saturating_add(first_slice.len());
                let next_disjoint = matches!(
                    iter.peek(),
                    Some(RenderCmd::SetBufferDataCpuSync {
                        buffer: next_buf,
                        offset: next_off,
                        ..
                    }) if *next_buf == buffer
                        && usize::try_from(*next_off).unwrap_or(0) >= prev_end
                );
                if next_disjoint {
                    let mut spans: [(i32, &[u8]); COALESCE_MAX] = [(0, &[]); COALESCE_MAX];
                    spans[0] = (offset, first_slice);
                    let mut count = 1usize;
                    while count < COALESCE_MAX {
                        let same_disjoint = matches!(
                            iter.peek(),
                            Some(RenderCmd::SetBufferDataCpuSync {
                                buffer: next_buf,
                                offset: next_off,
                                ..
                            }) if *next_buf == buffer
                                && usize::try_from(*next_off).unwrap_or(0) >= prev_end
                        );
                        if !same_disjoint {
                            break;
                        }
                        if let Some(RenderCmd::SetBufferDataCpuSync {
                            offset: next_off,
                            bytes: next_bytes,
                            ..
                        }) = iter.next()
                        {
                            let slice = &self.bytes[next_bytes.range()];
                            spans[count] = (next_off, slice);
                            prev_end = usize::try_from(next_off)
                                .unwrap_or(0)
                                .saturating_add(slice.len());
                            count += 1;
                        }
                    }
                    r.set_buffer_data_batch_cpu_sync(buffer, &spans[..count]);
                    continue;
                }
                r.set_buffer_data_cpu_sync(buffer, offset, first_slice);
                continue;
            }
            match cmd {
                RenderCmd::SetBufferData {
                    buffer,
                    offset,
                    bytes,
                } => coalesce_and_dispatch_upload(
                    &self.bytes,
                    &mut iter,
                    r,
                    CoalesceUploadKind::Default,
                    (buffer, offset, bytes),
                ),
                RenderCmd::SetBufferDataUboInline {
                    buffer,
                    offset,
                    bytes,
                } => coalesce_and_dispatch_upload(
                    &self.bytes,
                    &mut iter,
                    r,
                    CoalesceUploadKind::UboInline,
                    (buffer, offset, bytes),
                ),
                RenderCmd::SetBufferDataEngine {
                    buffer,
                    offset,
                    bytes,
                } => coalesce_and_dispatch_upload(
                    &self.bytes,
                    &mut iter,
                    r,
                    CoalesceUploadKind::Engine,
                    (buffer, offset, bytes),
                ),
                other => self.execute_cmd(other, r, shared, &mut saw_immediate_mask),
            }
        }
        shared.flush_immediate_counter(&mut saw_immediate_mask);
        drop(iter);
        self.cmds = cmds;
    }

    #[inline]
    #[allow(clippy::too_many_lines)]
    fn execute_cmd<F: CmdForm>(
        &self,
        cmd: RenderCmd<R, F>,
        r: &mut R,
        shared: &StreamShared<R>,
        saw_immediate_mask: &mut u8,
    ) {
        /// Call a method of the pipeline, or its `_mut` variant if the backend hands out
        /// the pipeline for exclusive use.
        macro_rules! pipeline {
            ($name:ident | $name_mut:ident($($arg:expr),* $(,)?)) => {
                match r.pipeline_mut() {
                    Some(pipeline) => pipeline.$name_mut($($arg),*),
                    None => r.pipeline().$name($($arg),*),
                }
            };
        }

        match cmd {
            RenderCmd::Draw {
                vertex_count,
                instance_count,
                first_vertex,
                first_instance,
            } => pipeline!(
                draw | draw_mut(vertex_count, instance_count, first_vertex, first_instance,)
            ),
            RenderCmd::DrawIndexed {
                index_count,
                instance_count,
                first_index,
                first_vertex,
                first_instance,
            } => pipeline!(
                draw_indexed
                    | draw_indexed_mut(
                        index_count,
                        instance_count,
                        first_index,
                        first_vertex,
                        first_instance,
                    )
            ),
            RenderCmd::DrawIndirect(buffer) => {
                pipeline!(draw_indirect | draw_indirect_mut(buffer.into()));
            }
            RenderCmd::DrawIndirectCount(args) => {
                let args = self.indirect_counts[args as usize];
                pipeline!(
                    draw_indirect_count
                        | draw_indirect_count_mut(
                            args.indirect_buffer,
                            args.parameter_buffer,
                            args.max_draw_count,
                            args.stride,
                        )
                );
            }
            RenderCmd::DrawIndexedIndirect(buffer) => {
                pipeline!(draw_indexed_indirect | draw_indexed_indirect_mut(buffer.into()));
            }
            RenderCmd::DrawIndexedIndirectCount(args) => {
                let args = self.indirect_counts[args as usize];
                pipeline!(
                    draw_indexed_indirect_count
                        | draw_indexed_indirect_count_mut(
                            args.indirect_buffer,
                            args.parameter_buffer,
                            args.max_draw_count,
                            args.stride,
                        )
                );
            }
            RenderCmd::DrawTexture(args) => {
                let args = &self.draw_textures[args as usize];
                pipeline!(
                    draw_texture
                        | draw_texture_mut(
                            &args.texture,
                            &args.sampler,
                            args.src_region,
                            args.dst_region,
                        )
                );
            }
            RenderCmd::DispatchCompute {
                groups_x,
                groups_y,
                groups_z,
            } => pipeline!(dispatch_compute | dispatch_compute_mut(groups_x, groups_y, groups_z)),
            RenderCmd::DispatchComputeIndirect(buffer) => {
                pipeline!(dispatch_compute_indirect | dispatch_compute_indirect_mut(buffer.into()));
            }
            RenderCmd::BeginIndependentComputeBatch => {
                pipeline!(begin_independent_compute_batch | begin_independent_compute_batch_mut());
            }
            RenderCmd::EndIndependentComputeBatch => {
                pipeline!(end_independent_compute_batch | end_independent_compute_batch_mut());
            }
            RenderCmd::ClearRenderTargetColor {
                index,
                layer,
                layer_count,
                component_mask,
                color,
            } => pipeline!(
                clear_render_target_color
                    | clear_render_target_color_mut(
                        index,
                        layer,
                        layer_count,
                        component_mask,
                        self.colors[color as usize],
                    )
            ),
            RenderCmd::ClearRenderTargetDepthStencil {
                layer,
                layer_count,
                depth_value,
                depth_mask,
                stencil_value,
                stencil_mask,
            } => pipeline!(
                clear_render_target_depth_stencil
                    | clear_render_target_depth_stencil_mut(
                        layer,
                        layer_count,
                        depth_value,
                        depth_mask,
                        stencil_value,
                        stencil_mask,
                    )
            ),
            RenderCmd::ClearBuffer {
                dest,
                offset,
                size,
                value,
            } => pipeline!(clear_buffer | clear_buffer_mut(dest, offset, size, value)),
            RenderCmd::CopyBuffer(args) => {
                let args = self.buffer_copies[args as usize];
                pipeline!(
                    copy_buffer
                        | copy_buffer_mut(
                            args.src,
                            args.dst,
                            args.src_offset,
                            args.dst_offset,
                            args.size,
                        )
                );
            }
            RenderCmd::SetBufferData {
                buffer,
                offset,
                bytes,
            } => r.set_buffer_data(buffer, offset, &self.bytes[bytes.range()]),
            RenderCmd::SetBufferDataEngine {
                buffer,
                offset,
                bytes,
            } => r.set_buffer_data_engine(buffer, offset, &self.bytes[bytes.range()]),
            RenderCmd::SetBufferDataCpuSync {
                buffer,
                offset,
                bytes,
            } => r.set_buffer_data_cpu_sync(buffer, offset, &self.bytes[bytes.range()]),
            RenderCmd::SetBufferDataBatchCpuSync { buffer, spans } => {
                const INLINE_SPANS: usize = 32;
                let span_entries = &self.buf_spans[spans.range()];
                if span_entries.len() <= INLINE_SPANS {
                    let mut inline: [(i32, &[u8]); INLINE_SPANS] = [(0, &[]); INLINE_SPANS];
                    for (dst, &(off, slice)) in inline.iter_mut().zip(span_entries.iter()) {
                        *dst = (off, &self.bytes[slice.range()]);
                    }
                    r.set_buffer_data_batch_cpu_sync(buffer, &inline[..span_entries.len()]);
                } else {
                    let refs: Vec<(i32, &[u8])> = span_entries
                        .iter()
                        .map(|&(off, slice)| (off, &self.bytes[slice.range()]))
                        .collect();
                    r.set_buffer_data_batch_cpu_sync(buffer, &refs);
                }
            }
            RenderCmd::SetBufferDataBatchOwned(idx) => {
                const INLINE_SPANS: usize = 32;
                let args = &self.owned_buf_batches[idx as usize];
                let span_entries = &self.owned_buf_spans[args.spans.range()];
                let buf_bytes: &[u8] = &args.bytes;
                if span_entries.len() <= INLINE_SPANS {
                    let mut inline: [(i32, &[u8]); INLINE_SPANS] = [(0, &[]); INLINE_SPANS];
                    for (dst, &(dst_off, src_off, len)) in
                        inline.iter_mut().zip(span_entries.iter())
                    {
                        let start = src_off as usize;
                        let end = start + len as usize;
                        *dst = (dst_off, &buf_bytes[start..end]);
                    }
                    r.set_buffer_data_batch_cpu_sync(args.buffer, &inline[..span_entries.len()]);
                } else {
                    let refs: Vec<(i32, &[u8])> = span_entries
                        .iter()
                        .map(|&(dst_off, src_off, len)| {
                            let start = src_off as usize;
                            let end = start + len as usize;
                            (dst_off, &buf_bytes[start..end])
                        })
                        .collect();
                    r.set_buffer_data_batch_cpu_sync(args.buffer, &refs);
                }
            }
            RenderCmd::SetBufferDataUboInline {
                buffer,
                offset,
                bytes,
            } => r.set_buffer_data_ubo_inline(buffer, offset, &self.bytes[bytes.range()]),
            RenderCmd::DeleteBuffer(buffer) => r.delete_buffer(buffer),
            RenderCmd::SetProgram(program) => {
                pipeline!(set_program | set_program_mut(&program));
                let shared_addr = std::ptr::from_ref(shared).addr();
                set_render_bound_program::<R>(shared_addr, program);
            }
            RenderCmd::ClearBoundProgram => {
                let shared_addr = std::ptr::from_ref(shared).addr();
                clear_render_bound_program(shared_addr);
            }
            RenderCmd::SetRenderTargets {
                colors,
                depth_stencil,
            } => {
                let slots = &self.rt_colors[colors.range()];
                let depth_stencil = depth_stencil.as_deref();
                let mut inline: [Option<&R::Texture>; 8] = [None; 8];
                if let Some(refs) = inline.get_mut(..slots.len()) {
                    for (dst, slot) in refs.iter_mut().zip(slots) {
                        *dst = slot.as_deref();
                    }
                    pipeline!(set_render_targets | set_render_targets_mut(refs, depth_stencil));
                } else {
                    let refs: Vec<Option<&R::Texture>> =
                        slots.iter().map(Option::as_deref).collect();
                    pipeline!(set_render_targets | set_render_targets_mut(&refs, depth_stencil));
                }
            }
            RenderCmd::SetImage {
                stage,
                binding,
                texture,
            } => pipeline!(set_image | set_image_mut(stage, binding, &texture)),
            RenderCmd::SetImages { stage, binds } => {
                with_sparse_refs(&self.sparse_textures[binds.range()], |refs| {
                    pipeline!(set_images | set_images_mut(stage, refs));
                });
            }
            RenderCmd::SetImageArray {
                stage,
                binding,
                array,
            } => pipeline!(set_image_array | set_image_array_mut(stage, binding, &array)),
            RenderCmd::SetImageArraySeparate {
                stage,
                set_index,
                array,
            } => pipeline!(
                set_image_array_separate | set_image_array_separate_mut(stage, set_index, &array)
            ),
            RenderCmd::SetTextureAndSampler {
                stage,
                binding,
                texture,
                sampler,
            } => pipeline!(
                set_texture_and_sampler
                    | set_texture_and_sampler_mut(stage, binding, &texture, sampler.as_deref(),)
            ),
            RenderCmd::SetTexturesAndSamplers { stage, binds } => {
                bind_textures::<R>(&self.texture_binds[binds.range()], |refs| {
                    pipeline!(
                        set_textures_and_samplers | set_textures_and_samplers_mut(stage, refs)
                    );
                });
            }
            RenderCmd::UnbindTexture { stage, binding } => {
                pipeline!(unbind_texture | unbind_texture_mut(stage, binding));
            }
            RenderCmd::SetTextureArray {
                stage,
                binding,
                array,
            } => pipeline!(set_texture_array | set_texture_array_mut(stage, binding, &array)),
            RenderCmd::SetTextureArraySeparate {
                stage,
                set_index,
                array,
            } => pipeline!(
                set_texture_array_separate
                    | set_texture_array_separate_mut(stage, set_index, &array)
            ),
            RenderCmd::ImageArraySetImages {
                array,
                index,
                images,
            } => with_refs(&self.textures[images.range()], |refs| {
                array.set_images(index, refs);
            }),
            RenderCmd::ImageArrayClearImages { array, indices } => {
                F::get(array).clear_images(&F::get(indices));
            }
            RenderCmd::TextureArraySetSamplers {
                array,
                index,
                samplers,
            } => with_refs(&self.samplers[samplers.range()], |refs| {
                array.set_samplers(index, refs);
            }),
            RenderCmd::TextureArraySetSamplersSparse { array, updates } => {
                with_sparse_refs(&self.sparse_samplers[updates.range()], |refs| {
                    array.set_samplers_sparse(refs);
                });
            }
            RenderCmd::TextureArraySetTextures {
                array,
                index,
                textures,
            } => with_refs(&self.textures[textures.range()], |refs| {
                array.set_textures(index, refs);
            }),
            RenderCmd::TextureArraySetTexturesSparse { array, updates } => {
                with_sparse_refs(&self.sparse_textures[updates.range()], |refs| {
                    array.set_textures_sparse(refs);
                });
            }
            RenderCmd::TextureArrayClearTextures { array, indices } => {
                F::get(array).clear_textures(&F::get(indices));
            }
            RenderCmd::SetStorageBuffers(s) => {
                let buffers = &self.buf_assigns[s.range()];
                pipeline!(set_storage_buffers | set_storage_buffers_mut(buffers));
            }
            RenderCmd::SetUniformBuffers(s) => {
                let buffers = &self.buf_assigns[s.range()];
                pipeline!(set_uniform_buffers | set_uniform_buffers_mut(buffers));
            }
            RenderCmd::SetTransformFeedbackBuffers(s) => {
                let buffers = &self.buf_ranges[s.range()];
                pipeline!(
                    set_transform_feedback_buffers | set_transform_feedback_buffers_mut(buffers)
                );
            }
            RenderCmd::SetIndexBuffer { buffer, index_type } => {
                pipeline!(set_index_buffer | set_index_buffer_mut(buffer.into(), index_type));
            }
            RenderCmd::SetVertexAttribs(s) => {
                let attribs = &self.va_descs[s.range()];
                pipeline!(set_vertex_attribs | set_vertex_attribs_mut(attribs));
            }
            RenderCmd::SetVertexBuffers(s) => {
                let buffers = &self.vb_descs[s.range()];
                pipeline!(set_vertex_buffers | set_vertex_buffers_mut(buffers));
            }
            RenderCmd::SetPrimitiveTopology(topology) => {
                pipeline!(set_primitive_topology | set_primitive_topology_mut(topology));
            }
            RenderCmd::SetBlendState { index, blend } => {
                let blend = self.blends[blend as usize];
                pipeline!(set_blend_state | set_blend_state_mut(index, blend));
            }
            RenderCmd::SetBlendStateAdvanced(blend) => {
                pipeline!(set_blend_state_advanced | set_blend_state_advanced_mut(blend));
            }
            RenderCmd::SetDepthBias {
                enables,
                factor,
                units,
                clamp,
            } => pipeline!(set_depth_bias | set_depth_bias_mut(enables, factor, units, clamp)),
            RenderCmd::SetDepthClamp(clamp) => {
                pipeline!(set_depth_clamp | set_depth_clamp_mut(clamp));
            }
            RenderCmd::SetDepthMode(mode) => pipeline!(set_depth_mode | set_depth_mode_mut(mode)),
            RenderCmd::SetDepthTest(test) => pipeline!(set_depth_test | set_depth_test_mut(test)),
            RenderCmd::SetFaceCulling { enable, face } => {
                pipeline!(set_face_culling | set_face_culling_mut(enable, face));
            }
            RenderCmd::SetFrontFace(face) => pipeline!(set_front_face | set_front_face_mut(face)),
            RenderCmd::SetAlphaTest {
                enable,
                reference,
                op,
            } => pipeline!(set_alpha_test | set_alpha_test_mut(enable, reference, op)),
            RenderCmd::SetLineParameters { width, smooth } => {
                pipeline!(set_line_parameters | set_line_parameters_mut(width, smooth));
            }
            RenderCmd::SetLogicOpState { enable, op } => {
                pipeline!(set_logic_op_state | set_logic_op_state_mut(enable, op));
            }
            RenderCmd::SetMultisampleState(state) => {
                pipeline!(set_multisample_state | set_multisample_state_mut(state));
            }
            RenderCmd::SetPatchParameters {
                vertices,
                outer,
                inner,
            } => pipeline!(
                set_patch_parameters
                    | set_patch_parameters_mut(
                        vertices,
                        &self.f32s[outer.range()],
                        &self.f32s[inner.range()],
                    )
            ),
            RenderCmd::SetPointParameters {
                size,
                is_program_point_size,
                enable_point_sprite,
                origin,
            } => pipeline!(
                set_point_parameters
                    | set_point_parameters_mut(
                        size,
                        is_program_point_size,
                        enable_point_sprite,
                        origin,
                    )
            ),
            RenderCmd::SetPolygonMode {
                front_mode,
                back_mode,
            } => pipeline!(set_polygon_mode | set_polygon_mode_mut(front_mode, back_mode)),
            RenderCmd::SetPrimitiveRestart { enable, index } => {
                pipeline!(set_primitive_restart | set_primitive_restart_mut(enable, index));
            }
            RenderCmd::SetRasterizerDiscard(discard) => {
                pipeline!(set_rasterizer_discard | set_rasterizer_discard_mut(discard));
            }
            RenderCmd::SetRenderTargetColorMasks(s) => {
                let masks = &self.color_masks[s.range()];
                pipeline!(set_render_target_color_masks | set_render_target_color_masks_mut(masks));
            }
            RenderCmd::SetScissors(s) => {
                pipeline!(set_scissors | set_scissors_mut(&self.scissors[s.range()]));
            }
            RenderCmd::SetStencilTest(test) => {
                let test = self.stencil_tests[test as usize];
                pipeline!(set_stencil_test | set_stencil_test_mut(test));
            }
            RenderCmd::SetUserClipDistance { index, enable_clip } => {
                pipeline!(set_user_clip_distance | set_user_clip_distance_mut(index, enable_clip));
            }
            RenderCmd::SetViewports(s) => {
                pipeline!(set_viewports | set_viewports_mut(&self.viewports[s.range()]));
            }
            RenderCmd::Barrier => pipeline!(barrier | barrier_mut()),
            RenderCmd::CommandBufferBarrier => {
                pipeline!(command_buffer_barrier | command_buffer_barrier_mut());
            }
            RenderCmd::TextureBarrier => pipeline!(texture_barrier | texture_barrier_mut()),
            RenderCmd::TextureBarrierTiled => {
                pipeline!(texture_barrier_tiled | texture_barrier_tiled_mut());
            }
            RenderCmd::PublishBufferWrites => {
                pipeline!(publish_buffer_writes | publish_buffer_writes_mut());
            }
            RenderCmd::InvalidateShaderDataCache => {
                pipeline!(invalidate_shader_data_cache | invalidate_shader_data_cache_mut());
            }
            RenderCmd::BeginTransformFeedback(t) => r.pipeline().begin_transform_feedback(t),
            RenderCmd::EndTransformFeedback => r.pipeline().end_transform_feedback(),
            // The slots are filled: `ReportCounter` was queued ahead of any use of
            // the counter it returned.
            RenderCmd::BeginHostConditionalRenderingValue {
                value,
                compare,
                is_equal,
            } => {
                if let Some(value) = value.get() {
                    r.pipeline()
                        .begin_host_conditional_rendering_value(value, compare, is_equal);
                }
            }
            RenderCmd::BeginHostConditionalRenderingEvent {
                value,
                compare,
                is_equal,
            } => {
                if let (Some(value), Some(compare)) = (value.get(), compare.get()) {
                    r.pipeline()
                        .begin_host_conditional_rendering_event(value, compare, is_equal);
                }
            }
            RenderCmd::EndHostConditionalRendering => {
                r.pipeline().end_host_conditional_rendering();
            }
            RenderCmd::CreateSync { id, strict } => {
                shared.flush_immediate_counter(saw_immediate_mask);
                let has_waiter = shared.sync_sig.has_waiter_for(id);
                r.create_sync(id, strict || has_waiter);
                if has_waiter {
                    r.flush_overdue_strict_sync();
                }
                shared.sync_sig.notify_created(id);
            }
            RenderCmd::SnapshotBufferForReadback {
                handle,
                offset,
                size,
                sync_id,
                on_retire,
            } => {
                // Without a snapshot, `on_retire` is dropped and the reader takes
                // the normal path.
                let _ = r.snapshot_buffer_for_readback(
                    F::get(handle),
                    F::get(offset),
                    F::get(size),
                    F::get(sync_id),
                    F::get(on_retire),
                );
            }
            RenderCmd::UpdateCounters => r.update_counters(),
            RenderCmd::PreFrame => r.pre_frame(),
            RenderCmd::ResetCounter(ct) => r.reset_counter(ct),
            RenderCmd::ReportCounter {
                slot,
                counter_type,
                divisor,
                host_reserved,
                notify_idx,
            } => {
                let ev = r.report_counter(counter_type, divisor, host_reserved);
                let immediate = ev.poll_result().is_some();
                shared
                    .host_predicates
                    .note(ev.supports_host_conditional_rendering());
                let _ = slot.set(ev);
                if immediate {
                    if let Some(&(tag, target_idx)) = self.counter_notifies.get(notify_idx as usize)
                    {
                        if let Some(target) =
                            self.counter_notify_targets.get(usize::from(target_idx))
                        {
                            target.push(tag);
                        }
                    } else {
                        let kind_bit = match counter_type {
                            CounterType::SamplesPassed => 1u8,
                            CounterType::PrimitivesGenerated => 1u8 << 1,
                            CounterType::TransformFeedbackPrimitivesWritten => 1u8 << 2,
                        };
                        *saw_immediate_mask |= kind_bit;
                    }
                }
            }
            RenderCmd::CounterSetInvalid { slot, value } => {
                if let Some(ev) = slot.get() {
                    ev.set_invalid(value);
                }
            }
            RenderCmd::Present {
                texture,
                crop,
                swap_buffers,
                seq,
            } => {
                shared.flush_immediate_counter(saw_immediate_mask);
                r.window().present(
                    &F::get::<Arc<R::Texture>>(texture),
                    F::get(crop),
                    F::get(swap_buffers),
                );
                shared.present_sig.notify_done(F::get(seq));
            }
            RenderCmd::TextureSetData { texture, data } => F::get(texture).set_data(F::get(data)),
            RenderCmd::TextureSetDataSlice { texture, bytes } => {
                texture.set_data_slice(&self.bytes[bytes.range()]);
            }
            RenderCmd::TextureClearZero(texture) => {
                let _ = texture.clear_zero();
            }
            RenderCmd::TextureCopyTo {
                src,
                dst,
                first_layer,
                first_level,
            } => F::get(src).copy_to(
                &F::get::<Arc<R::Texture>>(dst),
                F::get(first_layer),
                F::get(first_level),
            ),
            RenderCmd::TextureCopyToLayer {
                src,
                dst,
                src_layer,
                dst_layer,
                src_level,
                dst_level,
            } => F::get(src).copy_to_layer(
                &F::get::<Arc<R::Texture>>(dst),
                F::get(src_layer),
                F::get(dst_layer),
                F::get(src_level),
                F::get(dst_level),
            ),
            RenderCmd::TextureCopyToRegion {
                src,
                dst,
                src_region,
                dst_region,
                linear_filter,
            } => F::get(src).copy_to_region(
                &F::get::<Arc<R::Texture>>(dst),
                F::get(src_region),
                F::get(dst_region),
                F::get(linear_filter),
            ),
            RenderCmd::TextureCopyToRegionSrgbToLinear {
                src,
                dst,
                src_region,
                dst_region,
                linear_filter,
            } => F::get(src).copy_to_region_srgb_to_linear(
                &F::get::<Arc<R::Texture>>(dst),
                F::get(src_region),
                F::get(dst_region),
                F::get(linear_filter),
            ),
            RenderCmd::TextureCopyToBuffer {
                src,
                range,
                layer,
                level,
                stride,
            } => F::get(src).copy_to_buffer(
                F::get(range),
                F::get(layer),
                F::get(level),
                F::get(stride),
            ),
            RenderCmd::TextureCopyFromBuffer {
                dst,
                src,
                layer,
                level,
                row_stride,
            } => F::get(dst).copy_from_buffer(
                F::get(src),
                F::get(layer),
                F::get(level),
                F::get(row_stride),
            ),
            RenderCmd::TextureSetStorage { texture, buffer } => {
                F::get(texture).set_storage(F::get(buffer));
            }
            RenderCmd::TextureRelease(texture) => texture.release(),
            RenderCmd::DropTexture(t) => drop(t),
            RenderCmd::DropSampler(s) => drop(s),
            RenderCmd::DropProgram(p) => {
                let shared_addr = std::ptr::from_ref(shared).addr();
                clear_render_bound_program_if_eq::<R>(shared_addr, &p);
                drop(p);
            }
            RenderCmd::DropCounter(c) => drop(c),
            RenderCmd::DropImageArray(a) => drop(a),
            RenderCmd::DropTextureArray(a) => drop(a),
            RenderCmd::Custom(f) => {
                shared.flush_immediate_counter(saw_immediate_mask);
                f(r);
            }
            RenderCmd::Boxed(cmd) => self.execute_cmd(*cmd, r, shared, saw_immediate_mask),
        }
    }
}

thread_local! {
    /// `true` while executing a [`CommandBatch`] on the render thread so any
    /// re-entrant push (e.g. a drop callback queueing `DropTexture`) never
    /// blocks waiting for itself in [`BatchBackpressure::wait_below_resume`].
    static IN_RENDER_BATCH: Cell<bool> = const { Cell::new(false) };

    /// Currently bound `Arc<R::Program>` kept alive on the render thread per
    /// active [`StreamShared`] (keyed by `shared_addr: usize`), halving
    /// cross-core `Arc` refcount traffic on shader switches.
    static RENDER_BOUND_PROGRAMS: RefCell<Vec<(usize, Arc<dyn std::any::Any + Send + Sync>)>> =
        const { RefCell::new(Vec::new()) };
}

#[inline]
fn set_render_bound_program<R: BackendRenderer + 'static>(
    shared_addr: usize,
    program: Arc<R::Program>,
) {
    let erased: Arc<dyn std::any::Any + Send + Sync> = program;
    let prev = RENDER_BOUND_PROGRAMS.with(|cell| {
        let mut slots = cell.borrow_mut();
        for (addr, slot) in &mut *slots {
            if *addr == shared_addr {
                return Some(std::mem::replace(slot, erased));
            }
        }
        slots.push((shared_addr, erased));
        None
    });
    drop(prev);
}

#[inline]
fn clear_render_bound_program_if_eq<R: BackendRenderer + 'static>(
    shared_addr: usize,
    program: &Arc<R::Program>,
) {
    let target_ptr = Arc::as_ptr(program).addr();
    let prev = RENDER_BOUND_PROGRAMS.with(|cell| {
        let mut slots = cell.borrow_mut();
        slots
            .iter()
            .position(|(addr, slot)| {
                *addr == shared_addr
                    && slot
                        .downcast_ref::<R::Program>()
                        .is_some_and(|p| std::ptr::from_ref(p).addr() == target_ptr)
            })
            .map(|pos| slots.swap_remove(pos).1)
    });
    drop(prev);
}

#[inline]
fn clear_render_bound_program(shared_addr: usize) {
    let prev = RENDER_BOUND_PROGRAMS.with(|cell| {
        let mut slots = cell.borrow_mut();
        slots
            .iter()
            .position(|(addr, _)| *addr == shared_addr)
            .map(|pos| slots.swap_remove(pos).1)
    });
    drop(prev);
}

impl<R: BackendRenderer + 'static> RenderBatch<R> for CommandBatch<R> {
    fn run(mut self: Box<Self>, renderer: &mut R) {
        struct RunGuard<'a, R: BackendRenderer + 'static> {
            shared: &'a StreamShared<R>,
            prev_in_batch: bool,
        }
        impl<R: BackendRenderer + 'static> Drop for RunGuard<'_, R> {
            fn drop(&mut self) {
                IN_RENDER_BATCH.with(|flag| flag.set(self.prev_in_batch));
                self.shared.batch_bp.on_complete(&self.shared.present_sig);
            }
        }
        let Some(shared) = self.shared.take() else {
            return;
        };
        let prev_in_batch = IN_RENDER_BATCH.with(|flag| flag.replace(true));
        let _guard = RunGuard {
            shared: &shared,
            prev_in_batch,
        };
        self.execute(renderer, &shared);
        self.clear();
        let _ = shared.recycle.push(self);
    }
}

impl<R: BackendRenderer + 'static> Drop for CommandBatch<R> {
    fn drop(&mut self) {
        if let Some(shared) = self.shared.take() {
            shared.batch_bp.on_complete(&shared.present_sig);
        }
    }
}

/// Number of lock-free waiter target slots tracked by [`SyncSignal`].
const SYNC_WAITER_SLOTS: usize = 4;

/// RAII guard unregistering a waiter from [`SyncSignal`] on exit or panic.
struct SyncWaiterGuard<'a> {
    sig: &'a SyncSignal,
    slot: Option<usize>,
}

impl SyncWaiterGuard<'_> {
    #[inline]
    fn update_target(&self, target: u64) {
        if let Some(idx) = self.slot {
            self.sig.waited_targets[idx].store(target, Ordering::Release);
        }
    }
}

impl Drop for SyncWaiterGuard<'_> {
    #[inline]
    fn drop(&mut self) {
        if let Some(idx) = self.slot {
            self.sig.waited_targets[idx].store(0, Ordering::Release);
        } else {
            self.sig.overflow_waiters.fetch_sub(1, Ordering::Release);
        }
        self.sig.active_waiters.fetch_sub(1, Ordering::Release);
    }
}

/// Tracks the highest `create_sync(id)` processed by the render thread so
/// external threads calling `wait_sync(id)` can wait only for sync creation
/// and then wait on the GPU timeline semaphore directly without blocking
/// the render thread.
struct SyncSignal {
    /// Highest `id + 1` queued by producer (`0` = none). Only advanced while
    /// inside [`BatchStream::current`].
    queued_max: AtomicU64,
    /// Highest `id + 1` already shipped into the render thread's channel (`0` = none).
    /// Only advanced inside [`BatchStream::ship_current`] while holding `current`,
    /// letting [`BatchStream::wait_sync_created`] skip revoking the producer lock
    /// (`SYS_membarrier` IPI) when `id` is already in flight to `gal-render`.
    shipped_max: AtomicU64,
    /// Highest `id + 1` created on the render thread (`0` = none).
    done_fast: AtomicU64,
    /// Number of threads currently blocked in [`Self::wait_created`].
    active_waiters: AtomicU32,
    /// Number of concurrent waiters that did not fit in [`Self::waited_targets`].
    overflow_waiters: AtomicU32,
    /// Target values (`id + 1`, `0` = empty) currently awaited in
    /// [`Self::wait_created`] so `gal-render` immediately submits the active
    /// command buffer upon reaching a waited `CreateSync`.
    waited_targets: [AtomicU64; SYNC_WAITER_SLOTS],
    /// Shutdown flag to wake any waiters.
    closed: AtomicBool,
    /// Condition variable paired with `done_fast`.
    cv: (Mutex<()>, Condvar),
}

impl SyncSignal {
    const fn new() -> Self {
        Self {
            queued_max: AtomicU64::new(0),
            shipped_max: AtomicU64::new(0),
            done_fast: AtomicU64::new(0),
            active_waiters: AtomicU32::new(0),
            overflow_waiters: AtomicU32::new(0),
            waited_targets: [
                AtomicU64::new(0),
                AtomicU64::new(0),
                AtomicU64::new(0),
                AtomicU64::new(0),
            ],
            closed: AtomicBool::new(false),
            cv: (Mutex::new(()), Condvar::new()),
        }
    }

    #[inline]
    fn note_queued(&self, id: u64) {
        self.queued_max
            .fetch_max(id.saturating_add(1), Ordering::Release);
    }

    /// Record that every sync queued up to this point has been enqueued onto
    /// the render thread's channel. Must be called while inside `current`.
    #[inline]
    fn note_all_queued_shipped(&self) {
        let queued = self.queued_max.load(Ordering::Relaxed);
        if queued > self.shipped_max.load(Ordering::Relaxed) {
            self.shipped_max.store(queued, Ordering::Release);
        }
    }

    /// Whether `create_sync(id)` has already been shipped to the render thread.
    #[inline]
    fn is_shipped(&self, id: u64) -> bool {
        self.shipped_max.load(Ordering::Acquire) > id
    }

    /// Whether any thread is currently waiting for a sync creation.
    #[inline]
    fn has_active_waiters(&self) -> bool {
        self.active_waiters.load(Ordering::Relaxed) > 0
    }

    /// Whether a live thread is currently waiting in [`Self::wait_created`] for
    /// a sync at or before `id` that has not already been created and notified.
    #[inline]
    fn has_waiter_for(&self, id: u64) -> bool {
        if self.active_waiters.load(Ordering::Acquire) == 0 {
            return false;
        }
        let done = self.done_fast.load(Ordering::Acquire);
        let next = id.saturating_add(1);
        for slot in &self.waited_targets {
            let target = slot.load(Ordering::Acquire);
            // Ignore slots whose sync was already notified while the waiter wakes up,
            // so back-to-back `CreateSync` commands do not trigger duplicate flushes.
            if target > done && next >= target {
                return true;
            }
        }
        self.overflow_waiters.load(Ordering::Acquire) > 0
    }

    #[inline]
    fn notify_created(&self, id: u64) {
        let next = id.saturating_add(1);
        let prev = self.done_fast.fetch_max(next, Ordering::SeqCst);
        if next > prev && self.active_waiters.load(Ordering::SeqCst) > 0 {
            drop(self.cv.0.lock());
            self.cv.1.notify_all();
        }
    }

    /// Whether `create_sync(id)` has been processed.
    #[inline]
    fn is_created(&self, id: u64) -> bool {
        self.done_fast.load(Ordering::Acquire) > id
    }

    /// What to pass to [`Self::wait_created`] for `id`: `id + 1`, or less if `id`
    /// has not been queued.
    #[inline]
    fn wait_target(&self, id: u64) -> u64 {
        id.saturating_add(1)
            .min(self.queued_max.load(Ordering::Acquire))
    }

    fn register_waiter(&self, target: u64) -> SyncWaiterGuard<'_> {
        let claimed = self.waited_targets.iter().position(|slot| {
            slot.compare_exchange(0, target, Ordering::Release, Ordering::Relaxed)
                .is_ok()
        });
        if claimed.is_none() {
            self.overflow_waiters.fetch_add(1, Ordering::SeqCst);
        }
        self.active_waiters.fetch_add(1, Ordering::SeqCst);
        SyncWaiterGuard {
            sig: self,
            slot: claimed,
        }
    }

    fn wait_registered(&self, target: u64) {
        if target == 0 || self.done_fast.load(Ordering::SeqCst) >= target {
            return;
        }
        let mut guard = self.cv.0.lock();
        while self.done_fast.load(Ordering::Acquire) < target
            && !self.closed.load(Ordering::Acquire)
        {
            self.cv.1.wait(&mut guard);
        }
    }

    fn wait_created(&self, target: u64) {
        if target == 0 || self.done_fast.load(Ordering::Acquire) >= target {
            return;
        }
        let _guard = self.register_waiter(target);
        self.wait_registered(target);
    }

    fn close(&self) {
        self.closed.store(true, Ordering::SeqCst);
        drop(self.cv.0.lock());
        self.cv.1.notify_all();
    }
}

/// Tracks presented frames completed on the render thread for bounded
/// producer backpressure (`<= MAX_QUEUED_PRESENTS` frames ahead, tightening to
/// `MAX_QUEUED_PRESENTS_DURING_READBACK` while readbacks or sync waits are active).
struct PresentSignal {
    queued: AtomicU64,
    done_fast: AtomicU64,
    readback_active_until_present: AtomicU64,
    closed: AtomicBool,
    cv: (Mutex<u64>, Condvar),
}

impl PresentSignal {
    const fn new() -> Self {
        Self {
            queued: AtomicU64::new(0),
            done_fast: AtomicU64::new(0),
            readback_active_until_present: AtomicU64::new(0),
            closed: AtomicBool::new(false),
            cv: (Mutex::new(0), Condvar::new()),
        }
    }

    #[inline]
    fn next_seq(&self) -> u64 {
        self.queued.fetch_add(1, Ordering::AcqRel).saturating_add(1)
    }

    /// Record readback snapshot or guest sync-wait activity so subsequent
    /// presents tighten backpressure to 1 queued frame through `present_seq + 4`.
    #[inline]
    fn note_readback_activity(&self) {
        let target = self
            .queued
            .load(Ordering::Relaxed)
            .saturating_add(READBACK_PRESENT_BACKPRESSURE_WINDOW);
        if self.readback_active_until_present.load(Ordering::Relaxed) < target {
            self.readback_active_until_present
                .fetch_max(target, Ordering::Relaxed);
        }
    }

    /// Whether readback or guest sync-wait activity has occurred within the
    /// active present backpressure window (`queued < readback_active_until_present`).
    #[inline]
    fn is_readback_active(&self) -> bool {
        let until = self.readback_active_until_present.load(Ordering::Relaxed);
        until > 0 && self.queued.load(Ordering::Relaxed) < until
    }

    #[inline]
    fn max_queued_for(&self, seq: u64) -> u64 {
        if seq <= self.readback_active_until_present.load(Ordering::Relaxed) {
            MAX_QUEUED_PRESENTS_DURING_READBACK
        } else {
            MAX_QUEUED_PRESENTS
        }
    }

    #[inline]
    fn notify_done(&self, seq: u64) {
        let mut guard = self.cv.0.lock();
        if seq > *guard {
            *guard = seq;
            self.done_fast.store(seq, Ordering::Release);
            drop(guard);
            self.cv.1.notify_all();
        }
    }

    fn wait_backpressure(&self, seq: u64) {
        let max_queued = self.max_queued_for(seq);
        let min_done = seq.saturating_sub(max_queued);
        if min_done == 0 || self.done_fast.load(Ordering::Acquire) >= min_done {
            return;
        }
        let mut guard = self.cv.0.lock();
        while *guard < min_done && !self.closed.load(Ordering::Acquire) {
            self.cv.1.wait(&mut guard);
        }
    }

    fn close(&self) {
        self.closed.store(true, Ordering::Release);
        let _guard = self.cv.0.lock();
        self.cv.1.notify_all();
    }
}

/// Bounds uncompleted [`CommandBatch`]es queued ahead of `gal-render` so
/// `GPU.MainThread` cannot sprint far ahead of Vulkan recording and inflate
/// `wait_sync_created` tail latency.
struct BatchBackpressure {
    shipped: AtomicU64,
    completed: AtomicU64,
    waiters: AtomicU32,
    closed: AtomicBool,
    cv: (Mutex<()>, Condvar),
}

impl BatchBackpressure {
    const fn new() -> Self {
        Self {
            shipped: AtomicU64::new(0),
            completed: AtomicU64::new(0),
            waiters: AtomicU32::new(0),
            closed: AtomicBool::new(false),
            cv: (Mutex::new(()), Condvar::new()),
        }
    }

    /// Record a newly shipped batch and return the resulting in-flight count.
    #[inline]
    fn on_ship(&self) -> u64 {
        let shipped = self
            .shipped
            .fetch_add(1, Ordering::AcqRel)
            .saturating_add(1);
        let completed = self.completed.load(Ordering::Acquire);
        shipped.saturating_sub(completed)
    }

    /// Active in-flight batch cap, tightening during readback/sync-wait windows.
    #[inline]
    const fn max_in_flight(readback_active: bool) -> u64 {
        if readback_active {
            MAX_IN_FLIGHT_BATCHES_DURING_READBACK
        } else {
            MAX_IN_FLIGHT_BATCHES
        }
    }

    /// Active resume watermark, tightening during readback/sync-wait windows.
    #[inline]
    const fn resume_watermark(readback_active: bool) -> u64 {
        if readback_active {
            BATCH_BACKPRESSURE_RESUME_DURING_READBACK
        } else {
            BATCH_BACKPRESSURE_RESUME_IN_FLIGHT
        }
    }

    /// Current uncompleted batches in flight.
    #[inline]
    fn in_flight(&self) -> u64 {
        let shipped = self.shipped.load(Ordering::SeqCst);
        let completed = self.completed.load(Ordering::SeqCst);
        shipped.saturating_sub(completed)
    }

    /// Record completion (or unexecuted drop) of one shipped batch and wake any
    /// paused producer once in-flight batches drop to the active resume watermark.
    #[inline]
    fn on_complete(&self, present_sig: &PresentSignal) {
        let completed = self
            .completed
            .fetch_add(1, Ordering::SeqCst)
            .saturating_add(1);
        if self.waiters.load(Ordering::SeqCst) > 0 {
            let shipped = self.shipped.load(Ordering::SeqCst);
            let resume = Self::resume_watermark(present_sig.is_readback_active());
            if shipped.saturating_sub(completed) <= resume {
                drop(self.cv.0.lock());
                self.cv.1.notify_all();
            }
        }
    }

    /// Pause until in-flight batches drain to `<= resume_watermark(...)` or the
    /// stream closes. Never blocks on the render thread itself.
    #[cold]
    fn wait_below_resume<R: 'static>(&self, thread: &RenderThread<R>, present_sig: &PresentSignal) {
        struct WaiterGuard<'a>(&'a AtomicU32);
        impl Drop for WaiterGuard<'_> {
            fn drop(&mut self) {
                self.0.fetch_sub(1, Ordering::Release);
            }
        }
        if IN_RENDER_BATCH.with(Cell::get) || std::thread::current().name() == Some("gal-render") {
            return;
        }
        if self.in_flight() <= Self::resume_watermark(present_sig.is_readback_active())
            || self.closed.load(Ordering::Acquire)
            || thread.is_closed()
        {
            return;
        }
        self.waiters.fetch_add(1, Ordering::SeqCst);
        let _guard = WaiterGuard(&self.waiters);
        let mut guard = self.cv.0.lock();
        while self.in_flight() > Self::resume_watermark(present_sig.is_readback_active())
            && !self.closed.load(Ordering::Acquire)
            && !thread.is_closed()
        {
            self.cv.1.wait(&mut guard);
        }
    }

    fn close(&self) {
        self.closed.store(true, Ordering::SeqCst);
        drop(self.cv.0.lock());
        self.cv.1.notify_all();
    }
}

/// Whether the backend can predicate draws on its counters, learned from the ones
/// reported so far. Lets a predicate be queued for a counter that is itself still
/// waiting in the stream.
struct HostPredicateSupport(AtomicU8);

impl HostPredicateSupport {
    const UNKNOWN: u8 = 0;
    const SUPPORTED: u8 = 1;
    /// Final: one counter without support means the others cannot vouch for it.
    const UNSUPPORTED: u8 = 2;

    const fn new() -> Self {
        Self(AtomicU8::new(Self::UNKNOWN))
    }

    /// Note whether a newly reported counter supports predication.
    #[inline]
    fn note(&self, supported: bool) {
        self.0.fetch_max(
            if supported {
                Self::SUPPORTED
            } else {
                Self::UNSUPPORTED
            },
            Ordering::AcqRel,
        );
    }

    /// Whether every counter so far (and at least one) supports predication.
    #[inline]
    fn get(&self) -> bool {
        self.0.load(Ordering::Acquire) == Self::SUPPORTED
    }
}

/// Source of [`ProducerSlot::thread_id`].
static NEXT_THREAD_ID: AtomicU64 = AtomicU64::new(1);
/// Source of [`ProducerLock::stream_id`].
static NEXT_STREAM_ID: AtomicU64 = AtomicU64::new(1);

thread_local! {
    /// The calling thread's slot. It holds nothing of any stream, so a stream that is
    /// dropped leaves nothing behind in the threads that used it.
    static PRODUCER_SLOT: Arc<ProducerSlot> = Arc::new(ProducerSlot {
        thread_id: NEXT_THREAD_ID.fetch_add(1, Ordering::Relaxed),
        inside: CachePadded::new(AtomicU64::new(0)),
    });
}

/// What other threads need to know about a thread that is the producer of a stream.
struct ProducerSlot {
    /// Unique and never `0`.
    thread_id: u64,
    /// Id of the stream the thread is in as its producer (`0` = none). Only that
    /// thread writes it.
    inside: CachePadded<AtomicU64>,
}

impl ProducerSlot {
    /// Enter `lock` if the calling thread, whose slot this is, is its producer.
    #[inline]
    fn try_enter<T>(&self, lock: &ProducerLock<T>) -> Option<Inside<'_>> {
        if lock.producer.load(Ordering::Relaxed) != self.thread_id {
            return None;
        }
        let outer = self.inside.load(Ordering::Relaxed);
        if outer != 0 {
            assert_ne!(outer, lock.stream_id, "stream used while pushing to it");
            return None;
        }
        let producer = lock
            .fence
            .announce(&self.inside, lock.stream_id, &lock.producer);
        let inside = Inside(&self.inside);
        // The role may have been taken away just before the announcement. If it still
        // is ours now, whoever takes it away sees the announcement and waits.
        (producer == self.thread_id).then_some(inside)
    }
}

/// Clears [`ProducerSlot::inside`] when dropped, also if a push panics.
struct Inside<'a>(&'a AtomicU64);

impl Drop for Inside<'_> {
    #[inline]
    fn drop(&mut self) {
        self.0.store(0, Ordering::Release);
    }
}

/// Makes sure that a producer entering and a thread taking its role away cannot miss each
/// other: each stores something first ([`ProducerSlot::inside`] or
/// [`ProducerLock::producer`]), and then loads what the other one stores. At least one of
/// them has to see the store of the other.
///
/// That takes a full memory barrier between store and load on both sides. Producers enter
/// up to 100,000 times per frame, but rarely lose the role. So where Linux supports it,
/// they do without, and [`Self::fence_producer`] makes all threads of the process execute
/// a barrier wherever they are. If the producer is before its load by then, it still has
/// to load, and sees that the role is gone. If not, its store precedes that barrier as
/// well, so the calling thread sees it. The compiler must not swap the two either.
///
/// Everywhere else, producers execute the barrier themselves, which takes a few
/// nanoseconds. Windows has `FlushProcessWriteBuffers` for the other way, but that
/// interrupts all cores and waits for them. Threads that drop resources take the role away
/// often enough for this to stall the threads of the guest while they hold locks.
#[derive(Clone, Copy)]
struct ProducerFence {
    /// Whether [`membarrier`] works. If not, producers execute the barrier themselves.
    #[cfg(all(target_os = "linux", not(miri)))]
    membarrier: bool,
}

/// Issue the `membarrier` command `cmd`, and return whether it succeeded.
#[cfg(all(target_os = "linux", not(miri)))]
#[allow(unsafe_code)]
fn membarrier(cmd: libc::c_int) -> bool {
    let (flags, cpu): (libc::c_uint, libc::c_int) = (0, 0);
    // SAFETY: takes three integers and does not access any memory. Kernels that do not
    // know the system call or the command return an error.
    unsafe { libc::syscall(libc::SYS_membarrier, cmd, flags, cpu) == 0 }
}

#[cfg(all(target_os = "linux", not(miri)))]
impl ProducerFence {
    /// `MEMBARRIER_CMD_PRIVATE_EXPEDITED`: execute a memory barrier on every core running
    /// a thread of this process. Threads that are not running did so when they stopped.
    const BARRIER: libc::c_int = 1 << 3;
    /// `MEMBARRIER_CMD_REGISTER_PRIVATE_EXPEDITED`: has to precede the first
    /// [`Self::BARRIER`] of the process.
    const REGISTER: libc::c_int = 1 << 4;

    fn new() -> Self {
        static REGISTERED: OnceLock<bool> = OnceLock::new();
        Self {
            membarrier: *REGISTERED.get_or_init(|| membarrier(Self::REGISTER)),
        }
    }

    /// Store `value` in `inside`, and then load `producer`.
    #[inline]
    fn announce(self, inside: &AtomicU64, value: u64, producer: &AtomicU64) -> u64 {
        if self.membarrier {
            inside.store(value, Ordering::Release);
            std::sync::atomic::compiler_fence(Ordering::SeqCst);
            producer.load(Ordering::Acquire)
        } else {
            inside.swap(value, Ordering::SeqCst);
            producer.load(Ordering::SeqCst)
        }
    }

    /// After this, a producer either sees what the calling thread stored before, or the
    /// calling thread sees its [`Self::announce`].
    fn fence_producer(self) {
        fence(Ordering::SeqCst);
        if self.membarrier && !membarrier(Self::BARRIER) {
            // Not expected after registering, unless the kernel is out of memory or a
            // sandbox was set up since. Producers rely on it, so wait for as long as no
            // core could possibly delay a store instead.
            std::thread::sleep(Duration::from_millis(1));
        }
        fence(Ordering::SeqCst);
    }
}

#[cfg(any(miri, not(target_os = "linux")))]
impl ProducerFence {
    const fn new() -> Self {
        Self {}
    }

    /// Store `value` in `inside`, and then load `producer`.
    #[inline]
    #[allow(clippy::unused_self)]
    fn announce(self, inside: &AtomicU64, value: u64, producer: &AtomicU64) -> u64 {
        inside.swap(value, Ordering::SeqCst);
        producer.load(Ordering::SeqCst)
    }

    /// After this, a producer either sees what the calling thread stored before, or the
    /// calling thread sees its [`Self::announce`].
    #[allow(clippy::unused_self)]
    fn fence_producer(self) {
        fence(Ordering::SeqCst);
    }
}

/// A mutex that is nearly free for the one thread that does almost all the locking.
///
/// A thread that enters [`PRODUCER_STREAK`] times in a row becomes the *producer*. It
/// then enters by announcing itself in its [`ProducerSlot`] instead of locking the
/// mutex. Any other thread locks the mutex, takes the role away, and waits until the
/// producer is out. After that, everyone uses the mutex until the next streak.
///
/// Like with a mutex, entries never overlap, and each sees everything done in the
/// ones before it.
struct ProducerLock<T> {
    /// Unique and never `0`.
    stream_id: u64,
    /// `thread_id` of the producer (`0` = none). Only written while holding `mutex`.
    producer: AtomicU64,
    fence: ProducerFence,
    mutex: Mutex<ProducerState>,
    value: UnsafeCell<T>,
}

/// Part of [`ProducerLock`] that is only used while holding its mutex.
struct ProducerState {
    /// Slot of the current producer.
    slot: Option<Arc<ProducerSlot>>,
    /// `thread_id` of the last thread to lock the mutex.
    last_thread: u64,
    /// Number of times it did so since any other thread.
    streak: u32,
    /// When the role was last taken away.
    revoked_at: Option<Instant>,
    /// Times the mutex was locked.
    #[cfg(test)]
    locked: u64,
    /// Times the role was taken away.
    #[cfg(test)]
    revoked: u64,
}

// SAFETY: `value` is only accessed in `ProducerLock::with`, by one thread at a time,
// which makes this the same as a mutex.
#[allow(unsafe_code)]
unsafe impl<T: Send> Sync for ProducerLock<T> {}

impl<T> ProducerLock<T> {
    fn new(value: T) -> Self {
        Self::with_fence(value, ProducerFence::new())
    }

    fn with_fence(value: T, fence: ProducerFence) -> Self {
        Self {
            stream_id: NEXT_STREAM_ID.fetch_add(1, Ordering::Relaxed),
            producer: AtomicU64::new(0),
            fence,
            mutex: Mutex::new(ProducerState {
                slot: None,
                last_thread: 0,
                streak: 0,
                revoked_at: None,
                #[cfg(test)]
                locked: 0,
                #[cfg(test)]
                revoked: 0,
            }),
            value: UnsafeCell::new(value),
        }
    }

    /// Run `f` with exclusive access to the value. `f` must not use the lock again.
    #[inline]
    #[allow(unsafe_code)]
    fn with<U>(&self, f: impl FnOnce(&mut T) -> U) -> U {
        let mut f = Some(f);
        // Fails if the thread is exiting. The mutex still works then.
        let entered = PRODUCER_SLOT.try_with(|slot| {
            let _inside = slot.try_enter(self)?;
            // SAFETY: this thread is the producer and announced that it is inside.
            // Others wait for `_inside` to be dropped after taking the role away, and
            // `try_enter` rejects a nested call on this thread.
            f.take().map(|f| f(unsafe { &mut *self.value.get() }))
        });
        if let Ok(Some(result)) = entered {
            return result;
        }
        self.with_mutex(f.expect("only taken when entered"))
    }

    #[inline(never)]
    #[allow(unsafe_code)]
    fn with_mutex<U>(&self, f: impl FnOnce(&mut T) -> U) -> U {
        let mut state = self.mutex.lock();
        self.revoke(&mut state);
        // SAFETY: there is no producer, and none can appear while the mutex is held, so
        // every other thread is waiting for the mutex.
        let result = f(unsafe { &mut *self.value.get() });
        self.note_locked(&mut state);
        result
    }

    /// Take the producer role away from whoever has it, and wait until they are out.
    /// They never wait for anything while inside.
    fn revoke(&self, state: &mut ProducerState) {
        let Some(slot) = state.slot.take() else {
            return;
        };
        self.producer.store(0, Ordering::SeqCst);
        self.fence.fence_producer();
        let backoff = Backoff::new();
        while slot.inside.load(Ordering::SeqCst) == self.stream_id {
            if backoff.is_completed() {
                // Preempted while inside, so let it run even if it has a low priority.
                std::thread::sleep(Duration::from_micros(50));
            } else {
                backoff.snooze();
            }
        }
        state.revoked_at = Some(Instant::now());
        #[cfg(test)]
        {
            state.revoked += 1;
        }
    }

    /// Count an entry of the calling thread, and make it the producer when it is due.
    fn note_locked(&self, state: &mut ProducerState) {
        #[cfg(test)]
        {
            state.locked += 1;
        }
        let _ = PRODUCER_SLOT.try_with(|slot| {
            if state.last_thread != slot.thread_id {
                state.last_thread = slot.thread_id;
                state.streak = 0;
            }
            state.streak += 1;
            if state.streak < PRODUCER_STREAK {
                return;
            }
            // Also keeps the clock from being read on every entry.
            state.streak = 0;
            if state
                .revoked_at
                .is_none_or(|at| at.elapsed() >= PRODUCER_COOLDOWN)
            {
                state.slot = Some(Arc::clone(slot));
                self.producer.store(slot.thread_id, Ordering::Release);
            }
        });
    }
}

/// State shared between the producer side of a [`BatchStream`] and its batches
/// executing on the render thread.
struct StreamShared<R: BackendRenderer + 'static> {
    recycle: ArrayQueue<Box<CommandBatch<R>>>,
    sync_sig: SyncSignal,
    present_sig: PresentSignal,
    batch_bp: BatchBackpressure,
    host_predicates: HostPredicateSupport,
    /// Monotonic counter bumped on `gal-render` strictly AFTER populating
    /// `ThreadedCounterEvent::slot` for one or more immediately-resolved
    /// `RenderCmd::ReportCounter` commands in a drained batch, eliminating the
    /// `try_claim_counter_update() -> RenderCmd::UpdateCounters` round-trip.
    immediate_counter_gen: AtomicU64,
}

impl<R: BackendRenderer + 'static> StreamShared<R> {
    /// Tag bit (`bit 63`) identifying per-kind 16-bit packed immediate-counter
    /// generations (`bits 0..16` = `SamplesPassed`, `16..32` =
    /// `PrimitivesGenerated`, `32..48` = `TransformFeedbackPrimitivesWritten`).
    /// Starts at `0` (tag clear) until the first immediate counter resolves so
    /// `resolved_counter_generation()` equals `backend_gen` when idle.
    const PACKED_IMMEDIATE_TAG: u64 = 1u64 << 63;

    #[inline]
    fn flush_immediate_counter(&self, saw_immediate_mask: &mut u8) {
        let mask = *saw_immediate_mask;
        if mask != 0 {
            *saw_immediate_mask = 0;
            // Single writer (`gal-render` thread): advance only the 16-bit
            // lanes for counter kinds that resolved immediately in this batch.
            let cur = self.immediate_counter_gen.load(Ordering::Relaxed);
            let l0 = (cur & 0xFFFF).wrapping_add(u64::from(mask & 1)) & 0xFFFF;
            let l1 = ((cur >> 16) & 0xFFFF).wrapping_add(u64::from((mask >> 1) & 1)) & 0xFFFF;
            let l2 = ((cur >> 32) & 0xFFFF).wrapping_add(u64::from((mask >> 2) & 1)) & 0xFFFF;
            let next = Self::PACKED_IMMEDIATE_TAG | l0 | (l1 << 16) | (l2 << 32);
            self.immediate_counter_gen.store(next, Ordering::Release);
        }
    }
}

/// Exact bit-level shadow of a [`Viewport`] (so `-0.0` vs `+0.0` and `NaN`
/// never alias).
#[derive(Clone, Copy, PartialEq, Eq)]
struct ViewportShadow {
    region_bits: [u32; 4],
    swizzles: [ViewportSwizzle; 4],
    depth_bits: [u32; 2],
}

impl ViewportShadow {
    const ZERO: Self = Self {
        region_bits: [0; 4],
        swizzles: [ViewportSwizzle::PositiveX; 4],
        depth_bits: [0; 2],
    };

    #[inline]
    const fn from_vp(v: &Viewport) -> Self {
        Self {
            region_bits: [
                v.region.x.to_bits(),
                v.region.y.to_bits(),
                v.region.width.to_bits(),
                v.region.height.to_bits(),
            ],
            swizzles: [v.swizzle_x, v.swizzle_y, v.swizzle_z, v.swizzle_w],
            depth_bits: [v.depth_near.to_bits(), v.depth_far.to_bits()],
        }
    }
}

/// Exact bit-level shadow of a [`BlendDescriptor`].
#[derive(Clone, Copy, PartialEq, Eq)]
struct BlendShadow {
    enable: bool,
    constant_bits: [u32; 4],
    color_op: BlendOp,
    color_src_factor: BlendFactor,
    color_dst_factor: BlendFactor,
    alpha_op: BlendOp,
    alpha_src_factor: BlendFactor,
    alpha_dst_factor: BlendFactor,
}

impl BlendShadow {
    #[inline]
    const fn from_blend(b: &BlendDescriptor) -> Self {
        Self {
            enable: b.enable,
            constant_bits: [
                b.blend_constant.red.to_bits(),
                b.blend_constant.green.to_bits(),
                b.blend_constant.blue.to_bits(),
                b.blend_constant.alpha.to_bits(),
            ],
            color_op: b.color_op,
            color_src_factor: b.color_src_factor,
            color_dst_factor: b.color_dst_factor,
            alpha_op: b.alpha_op,
            alpha_src_factor: b.alpha_src_factor,
            alpha_dst_factor: b.alpha_dst_factor,
        }
    }
}

/// Placeholder value for uninitialized inline vertex-buffer shadow slots.
const EMPTY_VB: VertexBufferDescriptor = VertexBufferDescriptor {
    buffer: BufferRange::EMPTY,
    stride: 0,
    divisor: 0,
};

/// Placeholder value for uninitialized inline vertex-attribute shadow slots.
const EMPTY_VA: VertexAttribDescriptor = VertexAttribDescriptor {
    buffer_index: 0,
    offset: 0,
    is_zero: false,
    format: crate::Format::R8Unorm,
};

/// Zero rectangle constant for `const` initialization of [`ProducerShadow`].
const ZERO_RECT: Rectangle<i32> = Rectangle {
    x: 0,
    y: 0,
    width: 0,
    height: 0,
};

/// Producer-side state shadow inside [`BatchState`] that filters redundant
/// unchanged pipeline state and binding commands before copying into
/// [`CommandBatch`] arenas or cloning `Arc` resource handles.
///
/// Invalidated conservatively on `DeleteBuffer`, `DropTexture`, `TextureRelease`,
/// `TextureSetStorage`, `DropSampler`, `UnbindTexture`, `Custom`, and `invoke`.
struct ProducerShadow {
    index_buffer: Option<(BufferRange, IndexType)>,
    vertex_buffers: [VertexBufferDescriptor; 16],
    /// Active prefix length in `vertex_buffers`, or `u8::MAX` when invalidated.
    vertex_buffers_len: u8,
    vertex_attribs: [VertexAttribDescriptor; 32],
    /// Active prefix length in `vertex_attribs`, or `u8::MAX` when invalidated.
    vertex_attribs_len: u8,
    ubos: [Option<BufferRange>; 64],
    ssbos: [Option<BufferRange>; 64],
    /// Raw `Arc::as_ptr().addr()` of active render-target color attachments.
    rt_colors: [usize; 8],
    /// Active prefix length in `rt_colors`, or `u8::MAX` when invalidated.
    rt_color_len: u8,
    /// Raw `Arc::as_ptr().addr()` of active depth-stencil attachment (`0` = none).
    rt_depth: usize,
    /// Last `(stage, tex_addr, sampler_addr)` per binding `0..64` (graphics & compute).
    tex_binds_gfx: [Option<(ShaderStage, usize, usize)>; 64],
    tex_binds_comp: [Option<(ShaderStage, usize, usize)>; 64],
    /// Last `(stage, tex_addr)` per storage image binding `0..32` (graphics & compute).
    images_gfx: [Option<(ShaderStage, usize)>; 32],
    images_comp: [Option<(ShaderStage, usize)>; 32],
    /// Last `(stage, array_addr, mutation_seq)` per separate texture array set `0..8`.
    tex_arrays_sep_gfx: [Option<(ShaderStage, usize, u64)>; 8],
    tex_arrays_sep_comp: [Option<(ShaderStage, usize, u64)>; 8],
    /// Last `(stage, array_addr, mutation_seq)` per separate image array set `0..8`.
    img_arrays_sep_gfx: [Option<(ShaderStage, usize, u64)>; 8],
    img_arrays_sep_comp: [Option<(ShaderStage, usize, u64)>; 8],
    topology: Option<PrimitiveTopology>,
    depth_bias: Option<(PolygonModeMask, u32, u32, u32)>,
    depth_clamp: Option<bool>,
    depth_mode: Option<DepthMode>,
    depth_test: Option<DepthTestDescriptor>,
    face_culling: Option<(bool, Face)>,
    front_face: Option<FrontFace>,
    alpha_test: Option<(bool, u32, CompareOp)>,
    line_params: Option<(u32, bool)>,
    logic_op: Option<(bool, LogicalOp)>,
    multisample: Option<MultisampleDescriptor>,
    point_params: Option<(u32, bool, bool, Origin)>,
    polygon_mode: Option<(PolygonMode, PolygonMode)>,
    primitive_restart: Option<(bool, i32)>,
    rasterizer_discard: Option<bool>,
    stencil_test: Option<StencilTestDescriptor>,
    blends: [Option<BlendShadow>; 8],
    color_masks: [u32; 8],
    /// Active prefix length in `color_masks`, or `u8::MAX` when invalidated.
    color_masks_len: u8,
    scissors: [Rectangle<i32>; 16],
    /// Active prefix length in `scissors`, or `u8::MAX` when invalidated.
    scissors_len: u8,
    viewports: [ViewportShadow; 16],
    /// Active prefix length in `viewports`, or `u8::MAX` when invalidated.
    viewports_len: u8,
    /// Monotonic [`ThreadedProgram::id`](super::ThreadedProgram::id) bound by
    /// the last [`RenderCmd::SetProgram`], or `0` if none / dropped since.
    /// Intentionally NOT cleared by [`Self::invalidate_all`] because nothing
    /// else binds programs on the backend pipeline.
    last_program_id: u64,
    user_clip: [Option<bool>; 8],
}

impl ProducerShadow {
    const fn new() -> Self {
        Self {
            index_buffer: None,
            vertex_buffers: [EMPTY_VB; 16],
            vertex_buffers_len: u8::MAX,
            vertex_attribs: [EMPTY_VA; 32],
            vertex_attribs_len: u8::MAX,
            ubos: [None; 64],
            ssbos: [None; 64],
            rt_colors: [0; 8],
            rt_color_len: u8::MAX,
            rt_depth: 0,
            tex_binds_gfx: [None; 64],
            tex_binds_comp: [None; 64],
            images_gfx: [None; 32],
            images_comp: [None; 32],
            tex_arrays_sep_gfx: [None; 8],
            tex_arrays_sep_comp: [None; 8],
            img_arrays_sep_gfx: [None; 8],
            img_arrays_sep_comp: [None; 8],
            topology: None,
            depth_bias: None,
            depth_clamp: None,
            depth_mode: None,
            depth_test: None,
            face_culling: None,
            front_face: None,
            alpha_test: None,
            line_params: None,
            logic_op: None,
            multisample: None,
            point_params: None,
            polygon_mode: None,
            primitive_restart: None,
            rasterizer_discard: None,
            stencil_test: None,
            blends: [None; 8],
            color_masks: [0; 8],
            color_masks_len: u8::MAX,
            scissors: [ZERO_RECT; 16],
            scissors_len: u8::MAX,
            viewports: [ViewportShadow::ZERO; 16],
            viewports_len: u8::MAX,
            last_program_id: 0,
            user_clip: [None; 8],
        }
    }

    const fn invalidate_all(&mut self) {
        self.index_buffer = None;
        self.vertex_buffers_len = u8::MAX;
        self.vertex_attribs_len = u8::MAX;
        self.ubos = [None; 64];
        self.ssbos = [None; 64];
        self.rt_color_len = u8::MAX;
        self.tex_binds_gfx = [None; 64];
        self.tex_binds_comp = [None; 64];
        self.images_gfx = [None; 32];
        self.images_comp = [None; 32];
        self.tex_arrays_sep_gfx = [None; 8];
        self.tex_arrays_sep_comp = [None; 8];
        self.img_arrays_sep_gfx = [None; 8];
        self.img_arrays_sep_comp = [None; 8];
        self.topology = None;
        self.depth_bias = None;
        self.depth_clamp = None;
        self.depth_mode = None;
        self.depth_test = None;
        self.face_culling = None;
        self.front_face = None;
        self.alpha_test = None;
        self.line_params = None;
        self.logic_op = None;
        self.multisample = None;
        self.point_params = None;
        self.polygon_mode = None;
        self.primitive_restart = None;
        self.rasterizer_discard = None;
        self.stencil_test = None;
        self.blends = [None; 8];
        self.color_masks_len = u8::MAX;
        self.scissors_len = u8::MAX;
        self.viewports_len = u8::MAX;
        self.user_clip = [None; 8];
    }

    fn on_delete_buffer(&mut self, handle: BufferHandle) {
        if let Some((range, _)) = self.index_buffer {
            if range.handle == handle {
                self.index_buffer = None;
            }
        }
        let vb_len = usize::from(self.vertex_buffers_len);
        if vb_len <= self.vertex_buffers.len()
            && self.vertex_buffers[..vb_len]
                .iter()
                .any(|vb| vb.buffer.handle == handle)
        {
            self.vertex_buffers_len = u8::MAX;
        }
        for slot in &mut self.ubos {
            if let Some(range) = *slot {
                if range.handle == handle {
                    *slot = None;
                }
            }
        }
        for slot in &mut self.ssbos {
            if let Some(range) = *slot {
                if range.handle == handle {
                    *slot = None;
                }
            }
        }
    }

    const fn on_texture_dropped(&mut self) {
        self.rt_color_len = u8::MAX;
        self.tex_binds_gfx = [None; 64];
        self.tex_binds_comp = [None; 64];
        self.images_gfx = [None; 32];
        self.images_comp = [None; 32];
    }

    const fn on_texture_storage_changed(&mut self) {
        self.rt_color_len = u8::MAX;
        self.tex_binds_gfx = [None; 64];
        self.tex_binds_comp = [None; 64];
        self.images_gfx = [None; 32];
        self.images_comp = [None; 32];
    }

    #[inline]
    fn update_vertex_buffers(&mut self, vbs: &[VertexBufferDescriptor]) -> bool {
        if vbs.len() <= self.vertex_buffers.len() {
            if usize::from(self.vertex_buffers_len) == vbs.len()
                && self.vertex_buffers[..vbs.len()] == *vbs
            {
                return false;
            }
            self.vertex_buffers[..vbs.len()].copy_from_slice(vbs);
            self.vertex_buffers_len = u8::try_from(vbs.len()).unwrap_or(u8::MAX);
        } else {
            self.vertex_buffers_len = u8::MAX;
        }
        true
    }

    #[inline]
    fn update_vertex_attribs(&mut self, vas: &[VertexAttribDescriptor]) -> bool {
        if vas.len() <= self.vertex_attribs.len() {
            if usize::from(self.vertex_attribs_len) == vas.len()
                && self.vertex_attribs[..vas.len()] == *vas
            {
                return false;
            }
            self.vertex_attribs[..vas.len()].copy_from_slice(vas);
            self.vertex_attribs_len = u8::try_from(vas.len()).unwrap_or(u8::MAX);
        } else {
            self.vertex_attribs_len = u8::MAX;
        }
        true
    }

    const fn on_sampler_dropped(&mut self) {
        self.tex_binds_gfx = [None; 64];
        self.tex_binds_comp = [None; 64];
    }

    const fn on_texture_array_dropped(&mut self) {
        self.tex_arrays_sep_gfx = [None; 8];
        self.tex_arrays_sep_comp = [None; 8];
    }

    const fn on_image_array_dropped(&mut self) {
        self.img_arrays_sep_gfx = [None; 8];
        self.img_arrays_sep_comp = [None; 8];
    }

    #[inline]
    fn update_image(&mut self, stage: ShaderStage, binding: i32, tex_addr: usize) -> bool {
        let Ok(idx) = usize::try_from(binding) else {
            return true;
        };
        if idx >= 32 {
            return true;
        }
        let table = if stage == ShaderStage::Compute {
            &mut self.images_comp
        } else {
            &mut self.images_gfx
        };
        let next = Some((stage, tex_addr));
        if table[idx] == next {
            return false;
        }
        table[idx] = next;
        true
    }

    #[inline]
    fn update_tex_array_sep(
        &mut self,
        stage: ShaderStage,
        set_index: i32,
        addr: usize,
        mutation_seq: u64,
    ) -> bool {
        let Ok(idx) = usize::try_from(set_index) else {
            return true;
        };
        if idx >= 8 {
            return true;
        }
        let table = if stage == ShaderStage::Compute {
            &mut self.tex_arrays_sep_comp
        } else {
            &mut self.tex_arrays_sep_gfx
        };
        let next = Some((stage, addr, mutation_seq));
        if table[idx] == next {
            return false;
        }
        table[idx] = next;
        true
    }

    #[inline]
    fn update_img_array_sep(
        &mut self,
        stage: ShaderStage,
        set_index: i32,
        addr: usize,
        mutation_seq: u64,
    ) -> bool {
        let Ok(idx) = usize::try_from(set_index) else {
            return true;
        };
        if idx >= 8 {
            return true;
        }
        let table = if stage == ShaderStage::Compute {
            &mut self.img_arrays_sep_comp
        } else {
            &mut self.img_arrays_sep_gfx
        };
        let next = Some((stage, addr, mutation_seq));
        if table[idx] == next {
            return false;
        }
        table[idx] = next;
        true
    }

    #[inline]
    fn on_inline_texture_array(&mut self, stage: ShaderStage, binding: i32) {
        let start = usize::try_from(binding).unwrap_or(0);
        let table = if stage == ShaderStage::Compute {
            &mut self.tex_binds_comp
        } else {
            &mut self.tex_binds_gfx
        };
        if start < table.len() {
            table[start..].fill(None);
        }
    }

    #[inline]
    fn on_inline_image_array(&mut self, stage: ShaderStage, binding: i32) {
        let start = usize::try_from(binding).unwrap_or(0);
        let table = if stage == ShaderStage::Compute {
            &mut self.images_comp
        } else {
            &mut self.images_gfx
        };
        if start < table.len() {
            table[start..].fill(None);
        }
    }

    #[inline]
    fn on_unbind_texture(&mut self, stage: ShaderStage, binding: i32) {
        if let Ok(idx) = usize::try_from(binding) {
            if idx < 64 {
                if stage == ShaderStage::Compute {
                    self.tex_binds_comp[idx] = None;
                } else {
                    self.tex_binds_gfx[idx] = None;
                }
            }
        }
    }

    #[inline]
    fn update_ubo(&mut self, binding: i32, range: BufferRange) -> bool {
        let Ok(idx) = usize::try_from(binding) else {
            return true;
        };
        if idx >= 64 {
            return true;
        }
        let next = Some(range);
        if self.ubos[idx] == next {
            return false;
        }
        self.ubos[idx] = next;
        true
    }

    #[inline]
    fn update_ssbo(&mut self, binding: i32, range: BufferRange) -> bool {
        let Ok(idx) = usize::try_from(binding) else {
            return true;
        };
        if idx >= 64 {
            return true;
        }
        let next = Some(range);
        if self.ssbos[idx] == next {
            return false;
        }
        self.ssbos[idx] = next;
        true
    }

    #[inline]
    fn update_tex_bind(
        &mut self,
        stage: ShaderStage,
        binding: i32,
        tex_addr: usize,
        sampler_addr: usize,
    ) -> bool {
        let Ok(idx) = usize::try_from(binding) else {
            return true;
        };
        if idx >= 64 {
            return true;
        }
        let table = if stage == ShaderStage::Compute {
            &mut self.tex_binds_comp
        } else {
            &mut self.tex_binds_gfx
        };
        let next = Some((stage, tex_addr, sampler_addr));
        if table[idx] == next {
            return false;
        }
        table[idx] = next;
        true
    }
}

/// What the producer side of a [`BatchStream`] appends to.
struct BatchState<R: BackendRenderer + 'static> {
    batch: Box<CommandBatch<R>>,
    /// Producer-side shadow for deduplicating unchanged pipeline state and bindings.
    shadow: Box<ProducerShadow>,
    /// Set when `ship_current` crosses the active in-flight batch cap so
    /// `with_current` applies backpressure *after* releasing [`ProducerLock`].
    pending_backpressure: bool,
    /// Set when `ship_current` ships a batch carrying a readback snapshot so a
    /// following non-strict `CreateSync` that landed in a fresh batch after a
    /// 256-cmd auto-flush boundary split still ships immediately.
    last_shipped_had_readback: bool,
}

/// Batched command stream shared by [`super::ThreadedRenderer`],
/// [`super::ThreadedPipeline`], [`super::ThreadedWindow`], and all `Threaded*`
/// resource proxies.
pub struct BatchStream<R: BackendRenderer + 'static> {
    thread: Arc<RenderThread<R>>,
    current: ProducerLock<BatchState<R>>,
    shared: Arc<StreamShared<R>>,
    direct_reads_safe: bool,
}

impl<R: BackendRenderer + 'static> BatchStream<R> {
    pub(crate) fn new(thread: Arc<RenderThread<R>>, direct_reads_safe: bool) -> Self {
        Self {
            thread,
            current: ProducerLock::new(BatchState {
                batch: Box::new(CommandBatch::new()),
                shadow: Box::new(ProducerShadow::new()),
                pending_backpressure: false,
                last_shipped_had_readback: false,
            }),
            shared: Arc::new(StreamShared {
                recycle: ArrayQueue::new(RECYCLE_POOL_CAPACITY),
                sync_sig: SyncSignal::new(),
                present_sig: PresentSignal::new(),
                batch_bp: BatchBackpressure::new(),
                host_predicates: HostPredicateSupport::new(),
                immediate_counter_gen: AtomicU64::new(0),
            }),
            direct_reads_safe,
        }
    }

    #[inline]
    pub(crate) const fn thread(&self) -> &Arc<RenderThread<R>> {
        &self.thread
    }

    #[inline]
    pub(crate) const fn direct_reads_safe(&self) -> bool {
        self.direct_reads_safe
    }

    /// Monotonic counter incremented on `gal-render` strictly after populating
    /// immediately-resolved `RenderCmd::ReportCounter` slots in a batch.
    #[inline]
    #[must_use]
    pub(crate) fn immediate_counter_generation(&self) -> u64 {
        self.shared.immediate_counter_gen.load(Ordering::Acquire)
    }

    /// Whether draws can be predicated on the counter in `slot`, without waiting for
    /// the render thread to create it. `false` if that is not known yet.
    #[inline]
    pub(crate) fn supports_host_predicate(&self, slot: &AsyncCounterSlot<R>) -> bool {
        slot.get().map_or_else(
            || self.shared.host_predicates.get(),
            CounterEvent::supports_host_conditional_rendering,
        )
    }

    fn take_recycled(&self) -> Box<CommandBatch<R>> {
        self.shared
            .recycle
            .pop()
            .unwrap_or_else(|| Box::new(CommandBatch::new()))
    }

    fn ship_batch(&self, mut batch: Box<CommandBatch<R>>) -> bool {
        batch.shared = Some(Arc::clone(&self.shared));
        let in_flight = self.shared.batch_bp.on_ship();
        self.thread.run_batch(batch);
        in_flight >= BatchBackpressure::max_in_flight(self.shared.present_sig.is_readback_active())
    }

    /// Ship what is in the active batch, if anything. Has to happen before leaving
    /// [`Self::current`], so that nobody can overtake the batch in the channel.
    fn ship_current(&self, current: &mut BatchState<R>) {
        if current.batch.is_empty() {
            return;
        }
        let had_readback = current.batch.has_readback_snapshot();
        let batch = std::mem::replace(&mut current.batch, self.take_recycled());
        if had_readback {
            current.last_shipped_had_readback = true;
        }
        if self.ship_batch(batch) {
            current.pending_backpressure = true;
        }
        self.shared.sync_sig.note_all_queued_shipped();
    }

    /// Run `f` against the active [`BatchState`] under [`ProducerLock`], then
    /// apply bounded in-flight batch backpressure *outside* the lock if a shipped
    /// batch crossed the active in-flight cap.
    #[inline]
    fn with_current<U>(&self, f: impl FnOnce(&mut BatchState<R>) -> U) -> U {
        let mut wait_bp = false;
        let out = self.current.with(|cur| {
            let res = f(cur);
            if cur.pending_backpressure {
                cur.pending_backpressure = false;
                wait_bp = true;
            }
            res
        });
        if wait_bp {
            self.shared
                .batch_bp
                .wait_below_resume(&self.thread, &self.shared.present_sig);
        }
        out
    }

    /// Push a single command of any size into the active batch, auto-flushing if the
    /// batch reaches its command or byte threshold.
    pub(crate) fn push(&self, cmd: RenderCmd<R, Unpacked>) {
        if self.thread.is_closed() {
            return;
        }
        let is_snapshot = matches!(cmd, RenderCmd::SnapshotBufferForReadback { .. });
        if is_snapshot {
            self.shared.present_sig.note_readback_activity();
        }
        let deleted_buf = match &cmd {
            RenderCmd::DeleteBuffer(h) => Some(*h),
            _ => None,
        };
        let drops_tex = matches!(
            cmd,
            RenderCmd::DropTexture(_) | RenderCmd::TextureRelease(_)
        );
        let sets_tex_storage = matches!(cmd, RenderCmd::TextureSetStorage { .. });
        let drops_sampler = matches!(cmd, RenderCmd::DropSampler(_));
        let drops_tex_array = matches!(cmd, RenderCmd::DropTextureArray(_));
        let drops_img_array = matches!(cmd, RenderCmd::DropImageArray(_));
        let cmd = cmd.pack();
        self.with_current(|cur| {
            if is_snapshot {
                cur.batch.mark_readback_snapshot();
            }
            if let Some(h) = deleted_buf {
                cur.shadow.on_delete_buffer(h);
            }
            if drops_tex {
                cur.shadow.on_texture_dropped();
            } else if sets_tex_storage {
                cur.shadow.on_texture_storage_changed();
            }
            if drops_sampler {
                cur.shadow.on_sampler_dropped();
            }
            if drops_tex_array {
                cur.shadow.on_texture_array_dropped();
            }
            if drops_img_array {
                cur.shadow.on_image_array_dropped();
            }
            cur.batch.cmds.push(cmd);
            if cur.batch.should_flush() {
                self.ship_current(cur);
            }
        });
    }

    /// Like [`Self::push`], for a command in the form that batches hold.
    #[inline]
    pub(crate) fn push_packed(&self, cmd: RenderCmd<R>) {
        if self.thread.is_closed() {
            return;
        }
        self.with_current(|cur| {
            cur.batch.cmds.push(cmd);
            if cur.batch.should_flush_cmds() {
                self.ship_current(cur);
            }
        });
    }

    /// Queue a [`RenderCmd::SetProgram`], unless `program_id` is bound already.
    #[inline]
    pub(crate) fn push_set_program(&self, program_id: u64, program: &Arc<R::Program>) {
        if self.thread.is_closed() {
            return;
        }
        self.with_current(|cur| {
            if program_id != 0 && cur.shadow.last_program_id == program_id {
                return;
            }
            cur.shadow.last_program_id = program_id;
            cur.batch
                .cmds
                .push(RenderCmd::SetProgram(Arc::clone(program)));
            if cur.batch.should_flush_cmds() {
                self.ship_current(cur);
            }
        });
    }

    /// Queue [`RenderCmd::DropProgram`] and clear `last_program_id` if this
    /// program is the currently bound one.
    pub(crate) fn push_drop_program(&self, program_id: u64, program: Arc<R::Program>) {
        if self.thread.is_closed() {
            return;
        }
        self.with_current(|cur| {
            if program_id != 0 && cur.shadow.last_program_id == program_id {
                cur.shadow.last_program_id = 0;
            }
            cur.batch.cmds.push(RenderCmd::DropProgram(program));
            if cur.batch.should_flush() {
                self.ship_current(cur);
            }
        });
    }

    /// Queue [`RenderCmd::SetRenderTargets`] unless the exact texture pointers match.
    #[inline]
    pub(crate) fn push_set_render_targets(
        &self,
        colors: &[Option<&ThreadedTexture<R>>],
        depth_stencil: Option<&ThreadedTexture<R>>,
    ) {
        if self.thread.is_closed() {
            return;
        }
        let ds_addr = depth_stencil.map_or(0, |t| Arc::as_ptr(t.inner()).addr());
        self.with_current(|cur| {
            if colors.len() <= cur.shadow.rt_colors.len() {
                let same = cur.shadow.rt_depth == ds_addr
                    && usize::from(cur.shadow.rt_color_len) == colors.len()
                    && cur.shadow.rt_colors[..colors.len()]
                        .iter()
                        .zip(colors.iter())
                        .all(|(&prev, slot)| {
                            prev == slot.map_or(0, |t| Arc::as_ptr(t.inner()).addr())
                        });
                if same {
                    return;
                }
                for (dst, slot) in cur.shadow.rt_colors[..colors.len()]
                    .iter_mut()
                    .zip(colors.iter())
                {
                    *dst = slot.map_or(0, |t| Arc::as_ptr(t.inner()).addr());
                }
                cur.shadow.rt_color_len = u8::try_from(colors.len()).unwrap_or(u8::MAX);
                cur.shadow.rt_depth = ds_addr;
            } else {
                cur.shadow.rt_color_len = u8::MAX;
            }
            let colors_slice = cur.batch.push_rt_colors(colors);
            let depth_inner = depth_stencil.map(|t| Arc::clone(t.inner()));
            cur.batch.cmds.push(RenderCmd::SetRenderTargets {
                colors: colors_slice,
                depth_stencil: depth_inner,
            });
            if cur.batch.should_flush_cmds() {
                self.ship_current(cur);
            }
        });
    }

    /// Queue [`RenderCmd::SetImage`] unless `(stage, binding, texture)` matches.
    #[inline]
    pub(crate) fn push_set_image(
        &self,
        stage: ShaderStage,
        binding: i32,
        texture: &Arc<R::Texture>,
    ) {
        if self.thread.is_closed() {
            return;
        }
        let tex_addr = Arc::as_ptr(texture).addr();
        self.with_current(|cur| {
            if !cur.shadow.update_image(stage, binding, tex_addr) {
                return;
            }
            cur.batch.cmds.push(RenderCmd::SetImage {
                stage,
                binding,
                texture: Arc::clone(texture),
            });
            if cur.batch.should_flush() {
                self.ship_current(cur);
            }
        });
    }

    /// Filter unchanged storage image bindings from `bindings` before cloning
    /// `Arc`s and queuing [`RenderCmd::SetImages`].
    #[inline]
    pub(crate) fn push_set_images(
        &self,
        stage: ShaderStage,
        bindings: &[(i32, &ThreadedTexture<R>)],
    ) {
        if bindings.is_empty() || self.thread.is_closed() {
            return;
        }
        self.with_current(|cur| {
            let start = cur.batch.sparse_textures.len();
            for &(binding, texture) in bindings {
                let tex_inner = texture.inner();
                let tex_addr = Arc::as_ptr(tex_inner).addr();
                if cur.shadow.update_image(stage, binding, tex_addr) {
                    cur.batch
                        .sparse_textures
                        .push((binding, Arc::clone(tex_inner)));
                }
            }
            let count = cur.batch.sparse_textures.len() - start;
            if count > 0 {
                cur.batch.cmds.push(RenderCmd::SetImages {
                    stage,
                    binds: ArenaSlice::new(start, count),
                });
                if cur.batch.should_flush_cmds() {
                    self.ship_current(cur);
                }
            }
        });
    }

    /// Queue [`RenderCmd::SetImageArray`] and invalidate covered inline image shadow slots.
    #[inline]
    pub(crate) fn push_set_image_array(
        &self,
        stage: ShaderStage,
        binding: i32,
        array: &Arc<R::ImageArray>,
    ) {
        if self.thread.is_closed() {
            return;
        }
        self.with_current(|cur| {
            cur.shadow.on_inline_image_array(stage, binding);
            cur.batch.cmds.push(RenderCmd::SetImageArray {
                stage,
                binding,
                array: Arc::clone(array),
            });
            if cur.batch.should_flush() {
                self.ship_current(cur);
            }
        });
    }

    /// Queue [`RenderCmd::SetTextureArray`] and invalidate covered inline texture shadow slots.
    #[inline]
    pub(crate) fn push_set_texture_array(
        &self,
        stage: ShaderStage,
        binding: i32,
        array: &Arc<R::TextureArray>,
    ) {
        if self.thread.is_closed() {
            return;
        }
        self.with_current(|cur| {
            cur.shadow.on_inline_texture_array(stage, binding);
            cur.batch.cmds.push(RenderCmd::SetTextureArray {
                stage,
                binding,
                array: Arc::clone(array),
            });
            if cur.batch.should_flush() {
                self.ship_current(cur);
            }
        });
    }

    /// Queue [`RenderCmd::SetImageArraySeparate`] unless `(stage, set_index, array, seq)` matches.
    #[inline]
    pub(crate) fn push_set_image_array_separate(
        &self,
        stage: ShaderStage,
        set_index: i32,
        array: &Arc<R::ImageArray>,
        mutation_seq: u64,
    ) {
        if self.thread.is_closed() {
            return;
        }
        let addr = Arc::as_ptr(array).addr();
        self.with_current(|cur| {
            if !cur
                .shadow
                .update_img_array_sep(stage, set_index, addr, mutation_seq)
            {
                return;
            }
            cur.batch.cmds.push(RenderCmd::SetImageArraySeparate {
                stage,
                set_index,
                array: Arc::clone(array),
            });
            if cur.batch.should_flush() {
                self.ship_current(cur);
            }
        });
    }

    /// Queue [`RenderCmd::SetTextureArraySeparate`] unless `(stage, set_index, array, seq)` matches.
    #[inline]
    pub(crate) fn push_set_texture_array_separate(
        &self,
        stage: ShaderStage,
        set_index: i32,
        array: &Arc<R::TextureArray>,
        mutation_seq: u64,
    ) {
        if self.thread.is_closed() {
            return;
        }
        let addr = Arc::as_ptr(array).addr();
        self.with_current(|cur| {
            if !cur
                .shadow
                .update_tex_array_sep(stage, set_index, addr, mutation_seq)
            {
                return;
            }
            cur.batch.cmds.push(RenderCmd::SetTextureArraySeparate {
                stage,
                set_index,
                array: Arc::clone(array),
            });
            if cur.batch.should_flush() {
                self.ship_current(cur);
            }
        });
    }

    /// Queue [`RenderCmd::SetTextureAndSampler`] unless `(stage, binding, texture, sampler)` matches.
    #[inline]
    pub(crate) fn push_set_texture_and_sampler(
        &self,
        stage: ShaderStage,
        binding: i32,
        texture: &Arc<R::Texture>,
        sampler: Option<&Arc<R::Sampler>>,
    ) {
        if self.thread.is_closed() {
            return;
        }
        let tex_addr = Arc::as_ptr(texture).addr();
        let samp_addr = sampler.map_or(0, |s| Arc::as_ptr(s).addr());
        self.with_current(|cur| {
            if !cur
                .shadow
                .update_tex_bind(stage, binding, tex_addr, samp_addr)
            {
                return;
            }
            cur.batch.cmds.push(RenderCmd::SetTextureAndSampler {
                stage,
                binding,
                texture: Arc::clone(texture),
                sampler: sampler.map(Arc::clone),
            });
            if cur.batch.should_flush() {
                self.ship_current(cur);
            }
        });
    }

    /// Filter unchanged bindings from `binds` before cloning `Arc`s and queuing
    /// [`RenderCmd::SetTexturesAndSamplers`].
    #[inline]
    #[allow(clippy::type_complexity)]
    pub(crate) fn push_set_textures_and_samplers(
        &self,
        stage: ShaderStage,
        binds: &[(i32, &ThreadedTexture<R>, Option<&ThreadedSampler<R>>)],
    ) {
        if binds.is_empty() || self.thread.is_closed() {
            return;
        }
        self.with_current(|cur| {
            let start = cur.batch.texture_binds.len();
            for &(binding, texture, sampler) in binds {
                let tex_inner = texture.inner();
                let samp_inner = sampler.map(ThreadedSampler::inner);
                let tex_addr = Arc::as_ptr(tex_inner).addr();
                let samp_addr = samp_inner.map_or(0, |s| Arc::as_ptr(s).addr());
                if cur
                    .shadow
                    .update_tex_bind(stage, binding, tex_addr, samp_addr)
                {
                    cur.batch.texture_binds.push((
                        binding,
                        Arc::clone(tex_inner),
                        samp_inner.map(Arc::clone),
                    ));
                }
            }
            let count = cur.batch.texture_binds.len() - start;
            if count > 0 {
                cur.batch.cmds.push(RenderCmd::SetTexturesAndSamplers {
                    stage,
                    binds: ArenaSlice::new(start, count),
                });
                if cur.batch.should_flush_cmds() {
                    self.ship_current(cur);
                }
            }
        });
    }

    /// Queue [`RenderCmd::UnbindTexture`] and clear its producer shadow slot.
    #[inline]
    pub(crate) fn push_unbind_texture(&self, stage: ShaderStage, binding: i32) {
        if self.thread.is_closed() {
            return;
        }
        self.with_current(|cur| {
            cur.shadow.on_unbind_texture(stage, binding);
            cur.batch
                .cmds
                .push(RenderCmd::UnbindTexture { stage, binding });
            if cur.batch.should_flush() {
                self.ship_current(cur);
            }
        });
    }

    /// Filter unchanged storage buffers before queuing [`RenderCmd::SetStorageBuffers`].
    #[inline]
    pub(crate) fn push_set_storage_buffers(&self, buffers: &[BufferAssignment]) {
        if buffers.is_empty() || self.thread.is_closed() {
            return;
        }
        self.with_current(|cur| {
            let start = cur.batch.buf_assigns.len();
            for &a in buffers {
                if cur.shadow.update_ssbo(a.binding, a.range) {
                    cur.batch.buf_assigns.push(a);
                }
            }
            let count = cur.batch.buf_assigns.len() - start;
            if count > 0 {
                cur.batch
                    .cmds
                    .push(RenderCmd::SetStorageBuffers(ArenaSlice::new(start, count)));
                if cur.batch.should_flush_cmds() {
                    self.ship_current(cur);
                }
            }
        });
    }

    /// Filter unchanged uniform buffers before queuing [`RenderCmd::SetUniformBuffers`].
    #[inline]
    pub(crate) fn push_set_uniform_buffers(&self, buffers: &[BufferAssignment]) {
        if buffers.is_empty() || self.thread.is_closed() {
            return;
        }
        self.with_current(|cur| {
            let start = cur.batch.buf_assigns.len();
            for &a in buffers {
                if cur.shadow.update_ubo(a.binding, a.range) {
                    cur.batch.buf_assigns.push(a);
                }
            }
            let count = cur.batch.buf_assigns.len() - start;
            if count > 0 {
                cur.batch
                    .cmds
                    .push(RenderCmd::SetUniformBuffers(ArenaSlice::new(start, count)));
                if cur.batch.should_flush_cmds() {
                    self.ship_current(cur);
                }
            }
        });
    }

    /// Queue [`RenderCmd::SetIndexBuffer`] unless `(buffer, index_type)` matches.
    #[inline]
    pub(crate) fn push_set_index_buffer(&self, buffer: BufferRange, index_type: IndexType) {
        if self.thread.is_closed() {
            return;
        }
        self.with_current(|cur| {
            let next = Some((buffer, index_type));
            if cur.shadow.index_buffer == next {
                return;
            }
            cur.shadow.index_buffer = next;
            cur.batch.cmds.push(RenderCmd::SetIndexBuffer {
                buffer: buffer.into(),
                index_type,
            });
            if cur.batch.should_flush_cmds() {
                self.ship_current(cur);
            }
        });
    }

    /// Queue [`RenderCmd::SetVertexAttribs`] unless the slice matches the last push.
    #[inline]
    pub(crate) fn push_set_vertex_attribs(&self, vertex_attribs: &[VertexAttribDescriptor]) {
        if self.thread.is_closed() {
            return;
        }
        self.with_current(|cur| {
            if !cur.shadow.update_vertex_attribs(vertex_attribs) {
                return;
            }
            let s = cur.batch.push_va_descs(vertex_attribs);
            cur.batch.cmds.push(RenderCmd::SetVertexAttribs(s));
            if cur.batch.should_flush_cmds() {
                self.ship_current(cur);
            }
        });
    }

    /// Queue [`RenderCmd::SetVertexBuffers`] unless the slice matches the last push.
    #[inline]
    pub(crate) fn push_set_vertex_buffers(&self, vertex_buffers: &[VertexBufferDescriptor]) {
        if self.thread.is_closed() {
            return;
        }
        self.with_current(|cur| {
            if !cur.shadow.update_vertex_buffers(vertex_buffers) {
                return;
            }
            let s = cur.batch.push_vb_descs(vertex_buffers);
            cur.batch.cmds.push(RenderCmd::SetVertexBuffers(s));
            if cur.batch.should_flush_cmds() {
                self.ship_current(cur);
            }
        });
    }

    /// Deduplicated combined buffer commit for graphics draws.
    #[inline]
    pub(crate) fn push_commit_graphics_draw_buffers(
        &self,
        index_buffer: Option<(BufferRange, IndexType)>,
        vertex_buffers: Option<&[VertexBufferDescriptor]>,
        storage_buffers: &[BufferAssignment],
        uniform_buffers: &[BufferAssignment],
    ) {
        if self.thread.is_closed()
            || (index_buffer.is_none()
                && vertex_buffers.is_none()
                && storage_buffers.is_empty()
                && uniform_buffers.is_empty())
        {
            return;
        }
        self.with_current(|cur| {
            let mut pushed = false;
            if let Some((buffer, index_type)) = index_buffer {
                let next = Some((buffer, index_type));
                if cur.shadow.index_buffer != next {
                    cur.shadow.index_buffer = next;
                    cur.batch.cmds.push(RenderCmd::SetIndexBuffer {
                        buffer: buffer.into(),
                        index_type,
                    });
                    pushed = true;
                }
            }
            if let Some(vbs) = vertex_buffers {
                if cur.shadow.update_vertex_buffers(vbs) {
                    let s = cur.batch.push_vb_descs(vbs);
                    cur.batch.cmds.push(RenderCmd::SetVertexBuffers(s));
                    pushed = true;
                }
            }
            if !storage_buffers.is_empty() {
                let start = cur.batch.buf_assigns.len();
                for &a in storage_buffers {
                    if cur.shadow.update_ssbo(a.binding, a.range) {
                        cur.batch.buf_assigns.push(a);
                    }
                }
                let count = cur.batch.buf_assigns.len() - start;
                if count > 0 {
                    cur.batch
                        .cmds
                        .push(RenderCmd::SetStorageBuffers(ArenaSlice::new(start, count)));
                    pushed = true;
                }
            }
            if !uniform_buffers.is_empty() {
                let start = cur.batch.buf_assigns.len();
                for &a in uniform_buffers {
                    if cur.shadow.update_ubo(a.binding, a.range) {
                        cur.batch.buf_assigns.push(a);
                    }
                }
                let count = cur.batch.buf_assigns.len() - start;
                if count > 0 {
                    cur.batch
                        .cmds
                        .push(RenderCmd::SetUniformBuffers(ArenaSlice::new(start, count)));
                    pushed = true;
                }
            }
            if pushed && cur.batch.should_flush_cmds() {
                self.ship_current(cur);
            }
        });
    }

    /// Queue [`RenderCmd::SetPrimitiveTopology`] if changed.
    #[inline]
    pub(crate) fn push_set_primitive_topology(&self, topology: PrimitiveTopology) {
        if self.thread.is_closed() {
            return;
        }
        self.with_current(|cur| {
            if cur.shadow.topology == Some(topology) {
                return;
            }
            cur.shadow.topology = Some(topology);
            cur.batch
                .cmds
                .push(RenderCmd::SetPrimitiveTopology(topology));
            if cur.batch.should_flush_cmds() {
                self.ship_current(cur);
            }
        });
    }

    /// Queue [`RenderCmd::SetBlendState`] if changed.
    #[inline]
    pub(crate) fn push_set_blend_state(&self, index: i32, blend: BlendDescriptor) {
        if self.thread.is_closed() {
            return;
        }
        let shadow = BlendShadow::from_blend(&blend);
        self.with_current(|cur| {
            if let Ok(idx) = usize::try_from(index) {
                if idx < 8 {
                    if cur.shadow.blends[idx] == Some(shadow) {
                        return;
                    }
                    cur.shadow.blends[idx] = Some(shadow);
                }
            }
            let idx = cur.batch.push_blend(blend);
            cur.batch
                .cmds
                .push(RenderCmd::SetBlendState { index, blend: idx });
            if cur.batch.should_flush() {
                self.ship_current(cur);
            }
        });
    }

    /// Queue [`RenderCmd::SetDepthBias`] if changed.
    #[inline]
    pub(crate) fn push_set_depth_bias(
        &self,
        enables: PolygonModeMask,
        factor: f32,
        units: f32,
        clamp: f32,
    ) {
        if self.thread.is_closed() {
            return;
        }
        let next = (enables, factor.to_bits(), units.to_bits(), clamp.to_bits());
        self.with_current(|cur| {
            if cur.shadow.depth_bias == Some(next) {
                return;
            }
            cur.shadow.depth_bias = Some(next);
            cur.batch.cmds.push(RenderCmd::SetDepthBias {
                enables,
                factor,
                units,
                clamp,
            });
            if cur.batch.should_flush() {
                self.ship_current(cur);
            }
        });
    }

    /// Queue [`RenderCmd::SetDepthClamp`] if changed.
    #[inline]
    pub(crate) fn push_set_depth_clamp(&self, clamp: bool) {
        if self.thread.is_closed() {
            return;
        }
        self.with_current(|cur| {
            if cur.shadow.depth_clamp == Some(clamp) {
                return;
            }
            cur.shadow.depth_clamp = Some(clamp);
            cur.batch.cmds.push(RenderCmd::SetDepthClamp(clamp));
            if cur.batch.should_flush() {
                self.ship_current(cur);
            }
        });
    }

    /// Queue [`RenderCmd::SetDepthMode`] if changed.
    #[inline]
    pub(crate) fn push_set_depth_mode(&self, mode: DepthMode) {
        if self.thread.is_closed() {
            return;
        }
        self.with_current(|cur| {
            if cur.shadow.depth_mode == Some(mode) {
                return;
            }
            cur.shadow.depth_mode = Some(mode);
            cur.batch.cmds.push(RenderCmd::SetDepthMode(mode));
            if cur.batch.should_flush() {
                self.ship_current(cur);
            }
        });
    }

    /// Queue [`RenderCmd::SetDepthTest`] if changed.
    #[inline]
    pub(crate) fn push_set_depth_test(&self, depth_test: DepthTestDescriptor) {
        if self.thread.is_closed() {
            return;
        }
        self.with_current(|cur| {
            if cur.shadow.depth_test == Some(depth_test) {
                return;
            }
            cur.shadow.depth_test = Some(depth_test);
            cur.batch.cmds.push(RenderCmd::SetDepthTest(depth_test));
            if cur.batch.should_flush() {
                self.ship_current(cur);
            }
        });
    }

    /// Queue [`RenderCmd::SetFaceCulling`] if changed.
    #[inline]
    pub(crate) fn push_set_face_culling(&self, enable: bool, face: Face) {
        if self.thread.is_closed() {
            return;
        }
        self.with_current(|cur| {
            if cur.shadow.face_culling == Some((enable, face)) {
                return;
            }
            cur.shadow.face_culling = Some((enable, face));
            cur.batch
                .cmds
                .push(RenderCmd::SetFaceCulling { enable, face });
            if cur.batch.should_flush() {
                self.ship_current(cur);
            }
        });
    }

    /// Queue [`RenderCmd::SetFrontFace`] if changed.
    #[inline]
    pub(crate) fn push_set_front_face(&self, front_face: FrontFace) {
        if self.thread.is_closed() {
            return;
        }
        self.with_current(|cur| {
            if cur.shadow.front_face == Some(front_face) {
                return;
            }
            cur.shadow.front_face = Some(front_face);
            cur.batch.cmds.push(RenderCmd::SetFrontFace(front_face));
            if cur.batch.should_flush() {
                self.ship_current(cur);
            }
        });
    }

    /// Queue [`RenderCmd::SetAlphaTest`] if changed.
    #[inline]
    pub(crate) fn push_set_alpha_test(&self, enable: bool, reference: f32, op: CompareOp) {
        if self.thread.is_closed() {
            return;
        }
        let next = (enable, reference.to_bits(), op);
        self.with_current(|cur| {
            if cur.shadow.alpha_test == Some(next) {
                return;
            }
            cur.shadow.alpha_test = Some(next);
            cur.batch.cmds.push(RenderCmd::SetAlphaTest {
                enable,
                reference,
                op,
            });
            if cur.batch.should_flush() {
                self.ship_current(cur);
            }
        });
    }

    /// Queue [`RenderCmd::SetLineParameters`] if changed.
    #[inline]
    pub(crate) fn push_set_line_parameters(&self, width: f32, smooth: bool) {
        if self.thread.is_closed() {
            return;
        }
        let next = (width.to_bits(), smooth);
        self.with_current(|cur| {
            if cur.shadow.line_params == Some(next) {
                return;
            }
            cur.shadow.line_params = Some(next);
            cur.batch
                .cmds
                .push(RenderCmd::SetLineParameters { width, smooth });
            if cur.batch.should_flush() {
                self.ship_current(cur);
            }
        });
    }

    /// Queue [`RenderCmd::SetLogicOpState`] if changed.
    #[inline]
    pub(crate) fn push_set_logic_op_state(&self, enable: bool, op: LogicalOp) {
        if self.thread.is_closed() {
            return;
        }
        self.with_current(|cur| {
            if cur.shadow.logic_op == Some((enable, op)) {
                return;
            }
            cur.shadow.logic_op = Some((enable, op));
            cur.batch
                .cmds
                .push(RenderCmd::SetLogicOpState { enable, op });
            if cur.batch.should_flush() {
                self.ship_current(cur);
            }
        });
    }

    /// Queue [`RenderCmd::SetMultisampleState`] if changed.
    #[inline]
    pub(crate) fn push_set_multisample_state(&self, multisample: MultisampleDescriptor) {
        if self.thread.is_closed() {
            return;
        }
        self.with_current(|cur| {
            if cur.shadow.multisample == Some(multisample) {
                return;
            }
            cur.shadow.multisample = Some(multisample);
            cur.batch
                .cmds
                .push(RenderCmd::SetMultisampleState(multisample));
            if cur.batch.should_flush() {
                self.ship_current(cur);
            }
        });
    }

    /// Queue [`RenderCmd::SetPointParameters`] if changed.
    #[inline]
    pub(crate) fn push_set_point_parameters(
        &self,
        size: f32,
        is_program_point_size: bool,
        enable_point_sprite: bool,
        origin: Origin,
    ) {
        if self.thread.is_closed() {
            return;
        }
        let next = (
            size.to_bits(),
            is_program_point_size,
            enable_point_sprite,
            origin,
        );
        self.with_current(|cur| {
            if cur.shadow.point_params == Some(next) {
                return;
            }
            cur.shadow.point_params = Some(next);
            cur.batch.cmds.push(RenderCmd::SetPointParameters {
                size,
                is_program_point_size,
                enable_point_sprite,
                origin,
            });
            if cur.batch.should_flush() {
                self.ship_current(cur);
            }
        });
    }

    /// Queue [`RenderCmd::SetPolygonMode`] if changed.
    #[inline]
    pub(crate) fn push_set_polygon_mode(&self, front_mode: PolygonMode, back_mode: PolygonMode) {
        if self.thread.is_closed() {
            return;
        }
        self.with_current(|cur| {
            if cur.shadow.polygon_mode == Some((front_mode, back_mode)) {
                return;
            }
            cur.shadow.polygon_mode = Some((front_mode, back_mode));
            cur.batch.cmds.push(RenderCmd::SetPolygonMode {
                front_mode,
                back_mode,
            });
            if cur.batch.should_flush() {
                self.ship_current(cur);
            }
        });
    }

    /// Queue [`RenderCmd::SetPrimitiveRestart`] if changed.
    #[inline]
    pub(crate) fn push_set_primitive_restart(&self, enable: bool, index: i32) {
        if self.thread.is_closed() {
            return;
        }
        self.with_current(|cur| {
            if cur.shadow.primitive_restart == Some((enable, index)) {
                return;
            }
            cur.shadow.primitive_restart = Some((enable, index));
            cur.batch
                .cmds
                .push(RenderCmd::SetPrimitiveRestart { enable, index });
            if cur.batch.should_flush() {
                self.ship_current(cur);
            }
        });
    }

    /// Queue [`RenderCmd::SetRasterizerDiscard`] if changed.
    #[inline]
    pub(crate) fn push_set_rasterizer_discard(&self, discard: bool) {
        if self.thread.is_closed() {
            return;
        }
        self.with_current(|cur| {
            if cur.shadow.rasterizer_discard == Some(discard) {
                return;
            }
            cur.shadow.rasterizer_discard = Some(discard);
            cur.batch
                .cmds
                .push(RenderCmd::SetRasterizerDiscard(discard));
            if cur.batch.should_flush() {
                self.ship_current(cur);
            }
        });
    }

    /// Queue [`RenderCmd::SetRenderTargetColorMasks`] if changed.
    #[inline]
    pub(crate) fn push_set_render_target_color_masks(&self, component_mask: &[u32]) {
        if self.thread.is_closed() {
            return;
        }
        self.with_current(|cur| {
            if component_mask.len() <= cur.shadow.color_masks.len() {
                if usize::from(cur.shadow.color_masks_len) == component_mask.len()
                    && cur.shadow.color_masks[..component_mask.len()] == *component_mask
                {
                    return;
                }
                cur.shadow.color_masks[..component_mask.len()].copy_from_slice(component_mask);
                cur.shadow.color_masks_len = u8::try_from(component_mask.len()).unwrap_or(u8::MAX);
            } else {
                cur.shadow.color_masks_len = u8::MAX;
            }
            let s = cur.batch.push_color_masks(component_mask);
            cur.batch.cmds.push(RenderCmd::SetRenderTargetColorMasks(s));
            if cur.batch.should_flush_cmds() {
                self.ship_current(cur);
            }
        });
    }

    /// Queue [`RenderCmd::SetScissors`] if changed.
    #[inline]
    pub(crate) fn push_set_scissors(&self, regions: &[Rectangle<i32>]) {
        if self.thread.is_closed() {
            return;
        }
        self.with_current(|cur| {
            if regions.len() <= cur.shadow.scissors.len() {
                if usize::from(cur.shadow.scissors_len) == regions.len()
                    && cur.shadow.scissors[..regions.len()] == *regions
                {
                    return;
                }
                cur.shadow.scissors[..regions.len()].copy_from_slice(regions);
                cur.shadow.scissors_len = u8::try_from(regions.len()).unwrap_or(u8::MAX);
            } else {
                cur.shadow.scissors_len = u8::MAX;
            }
            let s = cur.batch.push_scissors(regions);
            cur.batch.cmds.push(RenderCmd::SetScissors(s));
            if cur.batch.should_flush_cmds() {
                self.ship_current(cur);
            }
        });
    }

    /// Queue [`RenderCmd::SetStencilTest`] if changed.
    #[inline]
    pub(crate) fn push_set_stencil_test(&self, stencil_test: StencilTestDescriptor) {
        if self.thread.is_closed() {
            return;
        }
        self.with_current(|cur| {
            if cur.shadow.stencil_test == Some(stencil_test) {
                return;
            }
            cur.shadow.stencil_test = Some(stencil_test);
            let test = cur.batch.push_stencil_test(stencil_test);
            cur.batch.cmds.push(RenderCmd::SetStencilTest(test));
            if cur.batch.should_flush() {
                self.ship_current(cur);
            }
        });
    }

    /// Queue [`RenderCmd::SetUserClipDistance`] if changed.
    #[inline]
    pub(crate) fn push_set_user_clip_distance(&self, index: i32, enable_clip: bool) {
        if self.thread.is_closed() {
            return;
        }
        self.with_current(|cur| {
            if let Ok(idx) = usize::try_from(index) {
                if idx < 8 {
                    if cur.shadow.user_clip[idx] == Some(enable_clip) {
                        return;
                    }
                    cur.shadow.user_clip[idx] = Some(enable_clip);
                }
            }
            cur.batch
                .cmds
                .push(RenderCmd::SetUserClipDistance { index, enable_clip });
            if cur.batch.should_flush() {
                self.ship_current(cur);
            }
        });
    }

    /// Queue [`RenderCmd::SetViewports`] if changed.
    #[inline]
    pub(crate) fn push_set_viewports(&self, viewports: &[Viewport]) {
        if self.thread.is_closed() {
            return;
        }
        self.with_current(|cur| {
            if viewports.len() <= cur.shadow.viewports.len() {
                let same = usize::from(cur.shadow.viewports_len) == viewports.len()
                    && cur.shadow.viewports[..viewports.len()]
                        .iter()
                        .zip(viewports.iter())
                        .all(|(prev, vp)| *prev == ViewportShadow::from_vp(vp));
                if same {
                    return;
                }
                for (dst, src) in cur.shadow.viewports[..viewports.len()]
                    .iter_mut()
                    .zip(viewports.iter())
                {
                    *dst = ViewportShadow::from_vp(src);
                }
                cur.shadow.viewports_len = u8::try_from(viewports.len()).unwrap_or(u8::MAX);
            } else {
                cur.shadow.viewports_len = u8::MAX;
            }
            let s = cur.batch.push_viewports(viewports);
            cur.batch.cmds.push(RenderCmd::SetViewports(s));
            if cur.batch.should_flush_cmds() {
                self.ship_current(cur);
            }
        });
    }

    /// Mutate the active batch to append inline arena data + command(s),
    /// auto-flushing if the batch reaches its threshold.
    #[inline]
    pub(crate) fn with_batch(&self, f: impl FnOnce(&mut CommandBatch<R>)) {
        if self.thread.is_closed() {
            return;
        }
        self.with_current(|cur| {
            f(&mut cur.batch);
            if cur.batch.should_flush() {
                self.ship_current(cur);
            }
        });
    }

    /// Queue a `CreateSync` command. Strict syncs, and non-strict syncs that
    /// follow a readback snapshot in the same batch, are flushed immediately so
    /// the backend records and submits the work with minimal latency. Other
    /// non-strict syncs stay in the active batch until auto-flush or
    /// [`Self::wait_sync_created`].
    pub(crate) fn push_create_sync(&self, id: u64, strict: bool) {
        if self.thread.is_closed() {
            return;
        }
        self.with_current(|cur| {
            cur.batch.cmds.push(RenderCmd::CreateSync { id, strict });
            self.shared.sync_sig.note_queued(id);
            if strict
                || cur.batch.has_readback_snapshot()
                || cur.last_shipped_had_readback
                || cur.batch.cmds.len() >= CREATE_SYNC_FLUSH_THRESHOLD
                || cur.batch.should_flush()
                || self.shared.sync_sig.has_active_waiters()
            {
                self.ship_current(cur);
                cur.last_shipped_had_readback = false;
            }
        });
    }

    /// Flush any pending batch (unless `CreateSync(id)` is already shipped to
    /// the render thread) and wait until `CreateSync(id)` has executed on the
    /// render thread (without blocking the render thread on the GPU wait).
    pub(crate) fn wait_sync_created(&self, id: u64) {
        self.shared.present_sig.note_readback_activity();
        if self.shared.sync_sig.is_created(id) {
            return;
        }
        let initial_target = id.saturating_add(1);
        if self.shared.sync_sig.is_shipped(id) {
            self.shared.sync_sig.wait_created(initial_target);
            return;
        }
        // Register as an active waiter before shipping `current` so `gal-render`
        // already sees `has_waiter_for(id) == true` the instant it processes
        // `CreateSync(id)` and flushes the command buffer immediately.
        let guard = self.shared.sync_sig.register_waiter(initial_target);
        let target = self.current.with(|cur| {
            self.ship_current(cur);
            // Looked up while still inside `current`: a sync queued any later may
            // stay in the next batch, and nobody would flush that one for us.
            self.shared.sync_sig.wait_target(id)
        });
        if target != initial_target {
            guard.update_target(target);
        }
        self.shared.sync_sig.wait_registered(target);
    }

    /// Queue a `Present` command, flush immediately, and apply bounded
    /// frame-in-flight backpressure.
    pub(crate) fn push_present(
        &self,
        texture: Arc<R::Texture>,
        crop: ImageCrop,
        swap_buffers: Box<dyn FnOnce() + Send>,
    ) {
        if self.thread.is_closed() {
            return;
        }
        let seq = self.shared.present_sig.next_seq();
        let cmd = Box::new(RenderCmd::Present {
            texture,
            crop,
            swap_buffers,
            seq,
        });
        self.current.with(|cur| {
            cur.batch.cmds.push(RenderCmd::Boxed(cmd));
            self.ship_current(cur);
        });
        self.shared.present_sig.wait_backpressure(seq);
    }

    /// Flush all buffered commands to the render thread without blocking.
    pub(crate) fn flush(&self) {
        self.current.with(|cur| self.ship_current(cur));
    }

    /// Queue a custom closure onto the batch stream (preserves strict FIFO
    /// ordering relative to typed batched commands).
    #[inline]
    pub(crate) fn run<F>(&self, command: F)
    where
        F: FnOnce(&mut R) + Send + 'static,
    {
        if self.thread.is_closed() {
            return;
        }
        self.with_current(|cur| {
            cur.shadow.invalidate_all();
            cur.batch.cmds.push(RenderCmd::Custom(Box::new(command)));
            if cur.batch.should_flush() {
                self.ship_current(cur);
            }
        });
    }

    /// Flush all buffered commands, then execute `command` synchronously on
    /// the render thread and return its result, attributing any profiled wait
    /// time to `site`.
    pub(crate) fn invoke_tagged<T, F>(&self, site: u8, command: F) -> T
    where
        F: FnOnce(&mut R) -> T + Send + 'static,
        T: Send + 'static,
    {
        let t0 =
            ryujinx_common::performance_counter::perf_prof::enabled().then(std::time::Instant::now);
        let (result_tx, result_rx) = crossbeam::channel::bounded::<T>(1);
        self.current.with(|cur| {
            cur.shadow.invalidate_all();
            self.ship_current(cur);
            self.thread.run(move |renderer| {
                let _ = result_tx.send(command(renderer));
            });
        });
        let res = result_rx
            .recv()
            .expect("render thread dropped before producing a result");
        if let Some(t0) = t0 {
            ryujinx_common::performance_counter::perf_prof::record_gal_m_invk_site(
                site,
                u64::try_from(t0.elapsed().as_nanos()).unwrap_or(u64::MAX),
            );
        }
        res
    }

    /// Flush all buffered commands, then execute `command` synchronously on
    /// the render thread and return its result.
    pub(crate) fn invoke<T, F>(&self, command: F) -> T
    where
        F: FnOnce(&mut R) -> T + Send + 'static,
        T: Send + 'static,
    {
        self.invoke_tagged(0, command)
    }

    /// Wake any blocked waiters without destroying the render thread so
    /// `gpu.stop()` can join `GPU.MainThread` before `context.dispose()`.
    pub(crate) fn begin_shutdown(&self) {
        self.shared.sync_sig.close();
        self.shared.present_sig.close();
        self.shared.batch_bp.close();
    }

    /// Flush pending commands, wake any blocked waiters, and shut down the
    /// render thread.
    pub(crate) fn shutdown(&self) {
        self.finish();
        self.thread.shutdown();
    }

    /// Flush pending commands, let go of the program, and wake any blocked waiters.
    fn finish(&self) {
        self.current.with(|cur| {
            // Release the render-thread-owned bound program on `gal-render`,
            // because this may be its last strong reference.
            if cur.shadow.last_program_id != 0 {
                cur.shadow.last_program_id = 0;
                cur.batch.cmds.push(RenderCmd::ClearBoundProgram);
            }
            self.ship_current(cur);
        });
        self.shared.sync_sig.close();
        self.shared.present_sig.close();
        self.shared.batch_bp.close();
    }
}

impl<R: BackendRenderer + 'static> Drop for BatchStream<R> {
    fn drop(&mut self) {
        self.finish();
    }
}

#[cfg(test)]
mod tests {
    use super::super::{ThreadedImageArray, ThreadedTextureArray};
    use super::super::{ThreadedPipeline, ThreadedProgram, ThreadedSampler, ThreadedTexture};
    use super::*;
    use dummy::DummyBackend;
    use std::panic::{AssertUnwindSafe, catch_unwind};
    use std::sync::mpsc::{Receiver, channel};

    /// Times the mutex of `lock` was locked, and times the producer lost its role.
    fn stats<T>(lock: &ProducerLock<T>) -> (u64, u64) {
        let state = lock.mutex.lock();
        (state.locked, state.revoked)
    }

    /// Use `lock` on the calling thread until it is the producer.
    fn become_producer<T>(lock: &ProducerLock<T>) {
        while lock.producer.load(Ordering::Acquire) == 0 {
            lock.with(|_| {});
        }
    }

    #[test]
    fn host_predicates_need_every_counter_to_support_them() {
        let support = HostPredicateSupport::new();
        assert!(!support.get(), "no counter seen yet");
        support.note(true);
        assert!(support.get());
        support.note(false);
        support.note(true);
        assert!(!support.get(), "one counter cannot be predicated on");
    }

    #[test]
    fn with_refs_passes_every_item_once_and_in_order() {
        for len in [1usize, 2, 16, 17, 40] {
            let items: Vec<Arc<usize>> = (0..len).map(Arc::new).collect();
            let mut seen = Vec::new();
            with_refs(&items, |refs| seen.extend(refs.iter().map(|&&n| n)));
            assert_eq!(seen, (0..len).collect::<Vec<_>>());
        }
        with_refs::<usize>(&[], |_| panic!("nothing to bind"));
    }

    #[test]
    fn the_producer_does_not_lock_the_mutex() {
        let lock = ProducerLock::new(0u64);
        for _ in 0..80_000 {
            lock.with(|n| *n += 1);
        }
        assert_eq!(stats(&lock), (u64::from(PRODUCER_STREAK), 0));

        // Another thread sees all of it, and takes the role away once.
        std::thread::scope(|scope| {
            scope.spawn(|| {
                for expected in 80_000..80_010 {
                    lock.with(|n| {
                        assert_eq!(*n, expected);
                        *n += 1;
                    });
                }
            });
        });
        assert_eq!(stats(&lock), (u64::from(PRODUCER_STREAK) + 10, 1));

        // The producer gets it back.
        become_producer(&lock);
        let before = stats(&lock);
        lock.with(|n| assert_eq!(*n, 80_010));
        assert_eq!(stats(&lock), before);
    }

    #[test]
    fn the_role_is_not_given_out_again_before_the_cooldown_ends() {
        let lock = ProducerLock::new(());
        become_producer(&lock);
        std::thread::scope(|scope| {
            scope.spawn(|| lock.with(|()| {}));
        });
        assert_eq!(stats(&lock).1, 1);

        // As if it was taken away later than now, so the test cannot be too slow.
        let hour = Duration::from_secs(3600);
        lock.mutex.lock().revoked_at = Some(Instant::now() + hour);
        for _ in 0..4 * PRODUCER_STREAK {
            lock.with(|()| {});
        }
        assert_eq!(lock.producer.load(Ordering::Acquire), 0, "too early");

        lock.mutex.lock().revoked_at = Instant::now().checked_sub(PRODUCER_COOLDOWN);
        for _ in 0..PRODUCER_STREAK {
            lock.with(|()| {});
        }
        assert_ne!(lock.producer.load(Ordering::Acquire), 0);
        assert_eq!(stats(&lock).1, 1, "nobody else took it away");
    }

    #[test]
    fn entries_of_different_threads_never_overlap() {
        const PER_PRODUCER: u64 = 400_000;
        const PER_OTHER: u64 = 3_000;
        // Not atomic, so an overlap would lose increments or tear the pair.
        let lock = ProducerLock::new((0u64, 0u64));
        let bump = || {
            lock.with(|(a, b)| {
                assert_eq!(a, b);
                *a += 1;
                std::hint::spin_loop();
                *b += 1;
            });
        };
        std::thread::scope(|scope| {
            // Two that keep taking the role from each other.
            for _ in 0..2 {
                scope.spawn(|| (0..PER_PRODUCER).for_each(|_| bump()));
            }
            for _ in 0..3 {
                scope.spawn(|| {
                    for i in 0..PER_OTHER {
                        bump();
                        for _ in 0..i % 512 {
                            std::hint::spin_loop();
                        }
                    }
                });
            }
        });
        let total = 2 * PER_PRODUCER + 3 * PER_OTHER;
        lock.with(|value| assert_eq!(*value, (total, total)));
        assert!(stats(&lock).1 > 0, "the role changed hands");
    }

    #[test]
    fn a_push_waits_for_the_producer_to_get_out() {
        let lock = ProducerLock::new(0);
        become_producer(&lock);
        let started = AtomicBool::new(false);
        std::thread::scope(|scope| {
            lock.with(|n| {
                let other = scope.spawn(|| {
                    started.store(true, Ordering::Release);
                    lock.with(|n| *n)
                });
                while !started.load(Ordering::Acquire) {
                    std::hint::spin_loop();
                }
                std::thread::sleep(std::time::Duration::from_millis(20));
                *n = 1;
                other
            })
            .join()
            .map(|seen| assert_eq!(seen, 1))
            .expect("other thread");
        });
    }

    #[test]
    fn nested_use_is_rejected_and_a_panic_does_not_lock_others_out() {
        let lock = ProducerLock::new(0);
        become_producer(&lock);
        let nested = catch_unwind(AssertUnwindSafe(|| {
            lock.with(|_| lock.with(|n| *n += 1));
        }));
        assert!(nested.is_err(), "two exclusive references");
        std::thread::scope(|scope| {
            scope.spawn(|| lock.with(|n| *n += 1));
        });
        lock.with(|n| assert_eq!(*n, 1));

        // A different stream is fine.
        let other = ProducerLock::new(0);
        become_producer(&lock);
        become_producer(&other);
        lock.with(|n| *n += other.with(|m| *m + 1));
        lock.with(|n| assert_eq!(*n, 2));
    }

    #[test]
    fn a_producer_that_exited_is_replaced() {
        let lock = ProducerLock::new(0);
        for expected in 0..3 {
            std::thread::scope(|scope| {
                scope.spawn(|| {
                    lock.with(|n| {
                        assert_eq!(*n, expected);
                        *n += 1;
                    });
                    become_producer(&lock);
                });
            });
        }
        become_producer(&lock);
        lock.with(|n| assert_eq!(*n, 3));
    }

    mod dummy {
        use crate::enums::*;
        use crate::traits::*;
        use crate::types::*;
        use std::fmt;
        use std::sync::mpsc;

        /// Implements methods by logging their name and arguments.
        macro_rules! logged {
            ($($name:ident($($arg:ident: $ty:ty),*);)*) => {$(
                fn $name(&self, $($arg: $ty),*) {
                    let args: &[&dyn fmt::Debug] = &[$(&$arg),*];
                    self.log(stringify!($name), args);
                }
            )*};
        }

        /// Like `logged`, for methods with a `_mut` variant.
        macro_rules! logged_with_mut {
            ($($name:ident | $name_mut:ident($($arg:ident: $ty:ty),*);)*) => {
                logged! { $($name($($arg: $ty),*);)* }
                $(fn $name_mut(&mut self, $($arg: $ty),*) {
                    let args: &[&dyn fmt::Debug] = &[$(&$arg),*];
                    self.log(stringify!($name_mut), args);
                })*
            };
        }

        /// Is every part of a backend, and logs what is called on it. Its own `Debug`
        /// output is `#` and its id, which tells the arguments of a call apart.
        pub struct DummyBackend {
            pub events: mpsc::Sender<String>,
            pub id: u64,
            /// Whether to hand out the pipeline for exclusive use.
            pub exclusive: bool,
            /// Whether to log when it is dropped, and on which thread.
            pub log_drop: bool,
            /// Whether to log `set_buffer_data` uploads.
            pub log_set_buffer_data: bool,
        }

        impl Drop for DummyBackend {
            fn drop(&mut self) {
                if self.log_drop {
                    let thread = std::thread::current();
                    self.log("drop", &[self, &thread.name().unwrap_or_default()]);
                }
            }
        }

        impl DummyBackend {
            fn log(&self, name: &str, args: &[&dyn fmt::Debug]) {
                let args: Vec<_> = args.iter().map(|arg| format!("{arg:?}")).collect();
                let _ = self.events.send(format!("{name}({})", args.join(", ")));
            }

            pub const fn new(events: mpsc::Sender<String>, id: u64) -> Self {
                Self {
                    events,
                    id,
                    exclusive: false,
                    log_drop: false,
                    log_set_buffer_data: false,
                }
            }

            pub fn part(&self, id: u64) -> Self {
                Self::new(self.events.clone(), id)
            }
        }

        impl fmt::Debug for DummyBackend {
            fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                write!(f, "#{}", self.id)
            }
        }

        impl Texture for DummyBackend {
            fn width(&self) -> i32 {
                1
            }
            fn height(&self) -> i32 {
                1
            }
            fn set_data_layer_level(&self, _: Vec<u8>, _: i32, _: i32) {}
            fn set_data_region(&self, _: Vec<u8>, _: i32, _: i32, _: Rectangle<i32>) {}
            fn get_data(&self) -> Vec<u8> {
                Vec::new()
            }
            fn get_data_layer_level(&self, _: i32, _: i32) -> Vec<u8> {
                Vec::new()
            }
            logged! {
                set_data(data: Vec<u8>);
                set_data_slice(data: &[u8]);
                copy_to(dst: &Self, layer: i32, level: i32);
                copy_to_layer(dst: &Self, a: i32, b: i32, c: i32, d: i32);
                copy_to_region(dst: &Self, from: Extents2D, to: Extents2D, linear: bool);
                copy_to_region_srgb_to_linear(
                    dst: &Self, from: Extents2D, to: Extents2D, linear: bool
                );
                copy_to_buffer(range: BufferRange, layer: i32, level: i32, stride: i32);
                set_storage(buffer: BufferRange);
                release();
            }
            fn create_view(&self, _: TextureCreateInfo, _: i32, _: i32) -> Self {
                self.part(0)
            }
        }

        impl Sampler for DummyBackend {}

        impl Program for DummyBackend {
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

        impl CounterEvent for DummyBackend {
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

        impl ImageArray for DummyBackend {
            type Texture = Self;
            fn set_images(&self, _: i32, _: &[&Self::Texture]) {}
        }

        impl TextureArray for DummyBackend {
            type Texture = Self;
            type Sampler = Self;
            fn set_samplers(&self, _: i32, _: &[&Self::Sampler]) {}
            fn set_textures(&self, _: i32, _: &[&Self::Texture]) {}
        }

        impl Window for DummyBackend {
            type Texture = Self;
            fn present(&self, _: &Self::Texture, _: ImageCrop, _: Box<dyn FnOnce() + Send>) {}
            fn set_size(&self, _: i32, _: i32) {}
            fn change_vsync_mode(&self, _: VSyncMode) {}
            fn set_anti_aliasing(&self, _: AntiAliasing) {}
            fn set_scaling_filter(&self, _: ScalingFilter) {}
            fn set_scaling_filter_level(&self, _: f32) {}
            fn set_color_space_passthrough(&self, _: bool) {}
        }

        impl Pipeline for DummyBackend {
            type Texture = Self;
            type Sampler = Self;
            type Program = Self;
            type CounterEvent = Self;
            type ImageArray = Self;
            type TextureArray = Self;
            logged! {
                begin_transform_feedback(topology: PrimitiveTopology);
                end_transform_feedback();
                end_host_conditional_rendering();
            }
            logged_with_mut! {
                draw | draw_mut(a: i32, b: i32, c: i32, d: i32);
                draw_indexed | draw_indexed_mut(a: i32, b: i32, c: i32, d: i32, e: i32);
                draw_indirect | draw_indirect_mut(buffer: BufferRange);
                draw_indirect_count | draw_indirect_count_mut(
                    buffer: BufferRange, count: BufferRange, max: i32, stride: i32
                );
                draw_indexed_indirect | draw_indexed_indirect_mut(buffer: BufferRange);
                draw_indexed_indirect_count | draw_indexed_indirect_count_mut(
                    buffer: BufferRange, count: BufferRange, max: i32, stride: i32
                );
                draw_texture | draw_texture_mut(
                    texture: &Self, sampler: &Self, from: Extents2DF, to: Extents2DF
                );
                dispatch_compute | dispatch_compute_mut(x: i32, y: i32, z: i32);
                dispatch_compute_indirect | dispatch_compute_indirect_mut(buffer: BufferRange);
                begin_independent_compute_batch | begin_independent_compute_batch_mut();
                end_independent_compute_batch | end_independent_compute_batch_mut();
                clear_render_target_color | clear_render_target_color_mut(
                    index: i32, layer: i32, layers: i32, mask: u32, color: ColorF
                );
                clear_render_target_depth_stencil | clear_render_target_depth_stencil_mut(
                    layer: i32, layers: i32, depth: f32, depth_mask: bool, stencil: i32, mask: i32
                );
                clear_buffer | clear_buffer_mut(dst: BufferHandle, a: i32, b: i32, value: u32);
                copy_buffer | copy_buffer_mut(
                    src: BufferHandle, dst: BufferHandle, a: i32, b: i32, size: i32
                );
                barrier | barrier_mut();
                command_buffer_barrier | command_buffer_barrier_mut();
                texture_barrier | texture_barrier_mut();
                texture_barrier_tiled | texture_barrier_tiled_mut();
                publish_buffer_writes | publish_buffer_writes_mut();
                set_program | set_program_mut(program: &Self);
                set_render_targets | set_render_targets_mut(
                    colors: &[Option<&Self>], depth_stencil: Option<&Self>
                );
                set_image | set_image_mut(stage: ShaderStage, binding: i32, texture: &Self);
                set_image_array | set_image_array_mut(
                    stage: ShaderStage, binding: i32, array: &Self
                );
                set_image_array_separate | set_image_array_separate_mut(
                    stage: ShaderStage, set: i32, array: &Self
                );
                set_texture_and_sampler | set_texture_and_sampler_mut(
                    stage: ShaderStage, binding: i32, texture: &Self, sampler: Option<&Self>
                );
                set_textures_and_samplers | set_textures_and_samplers_mut(
                    stage: ShaderStage, binds: &[(i32, &Self, Option<&Self>)]
                );
                unbind_texture | unbind_texture_mut(stage: ShaderStage, binding: i32);
                set_texture_array | set_texture_array_mut(
                    stage: ShaderStage, binding: i32, array: &Self
                );
                set_texture_array_separate | set_texture_array_separate_mut(
                    stage: ShaderStage, set: i32, array: &Self
                );
                set_storage_buffers | set_storage_buffers_mut(buffers: &[BufferAssignment]);
                set_uniform_buffers | set_uniform_buffers_mut(buffers: &[BufferAssignment]);
                set_transform_feedback_buffers | set_transform_feedback_buffers_mut(
                    buffers: &[BufferRange]
                );
                set_index_buffer | set_index_buffer_mut(buffer: BufferRange, kind: IndexType);
                set_vertex_attribs | set_vertex_attribs_mut(attribs: &[VertexAttribDescriptor]);
                set_vertex_buffers | set_vertex_buffers_mut(buffers: &[VertexBufferDescriptor]);
                set_primitive_topology | set_primitive_topology_mut(topology: PrimitiveTopology);
                set_blend_state | set_blend_state_mut(index: i32, blend: BlendDescriptor);
                set_blend_state_advanced | set_blend_state_advanced_mut(
                    blend: AdvancedBlendDescriptor
                );
                set_depth_bias | set_depth_bias_mut(
                    enables: PolygonModeMask, factor: f32, units: f32, clamp: f32
                );
                set_depth_clamp | set_depth_clamp_mut(clamp: bool);
                set_depth_mode | set_depth_mode_mut(mode: DepthMode);
                set_depth_test | set_depth_test_mut(test: DepthTestDescriptor);
                set_face_culling | set_face_culling_mut(enable: bool, face: Face);
                set_front_face | set_front_face_mut(face: FrontFace);
                set_alpha_test | set_alpha_test_mut(enable: bool, reference: f32, op: CompareOp);
                set_line_parameters | set_line_parameters_mut(width: f32, smooth: bool);
                set_logic_op_state | set_logic_op_state_mut(enable: bool, op: LogicalOp);
                set_multisample_state | set_multisample_state_mut(state: MultisampleDescriptor);
                set_patch_parameters | set_patch_parameters_mut(
                    vertices: i32, outer: &[f32], inner: &[f32]
                );
                set_point_parameters | set_point_parameters_mut(
                    size: f32, program_size: bool, sprite: bool, origin: Origin
                );
                set_polygon_mode | set_polygon_mode_mut(front: PolygonMode, back: PolygonMode);
                set_primitive_restart | set_primitive_restart_mut(enable: bool, index: i32);
                set_rasterizer_discard | set_rasterizer_discard_mut(discard: bool);
                set_render_target_color_masks | set_render_target_color_masks_mut(masks: &[u32]);
                set_scissors | set_scissors_mut(regions: &[Rectangle<i32>]);
                set_stencil_test | set_stencil_test_mut(test: StencilTestDescriptor);
                set_user_clip_distance | set_user_clip_distance_mut(index: i32, enable: bool);
                set_viewports | set_viewports_mut(viewports: &[Viewport]);
            }
            fn begin_host_conditional_rendering_event(
                &self,
                _: &Self::CounterEvent,
                _: &Self::CounterEvent,
                _: bool,
            ) {
            }
            fn begin_host_conditional_rendering_value(
                &self,
                _: &Self::CounterEvent,
                _: u64,
                _: bool,
            ) {
            }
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

        impl BackendRenderer for DummyBackend {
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
            fn pipeline_mut(&mut self) -> Option<&mut Self::Pipeline> {
                if self.exclusive { Some(self) } else { None }
            }
            fn window(&self) -> &Self::Window {
                self
            }
            fn create_texture(&self, _: TextureCreateInfo) -> Self::Texture {
                self.part(0)
            }
            fn create_sampler(&self, _: SamplerCreateInfo) -> Self::Sampler {
                self.part(0)
            }
            fn create_program(&self, _: &[ShaderSource], _: ShaderInfo) -> Self::Program {
                self.part(0)
            }
            fn create_image_array(&self, _: i32, _: bool) -> Self::ImageArray {
                self.part(0)
            }
            fn create_texture_array(&self, _: i32, _: bool) -> Self::TextureArray {
                self.part(0)
            }
            fn report_counter(&self, _: CounterType, _: f32, _: bool) -> Self::CounterEvent {
                self.part(0)
            }
            fn load_program_binary(&self, _: &[u8], _: bool, _: ShaderInfo) -> Self::Program {
                self.part(0)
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
            fn delete_buffer(&self, _: BufferHandle) {}
            fn get_buffer_data(&self, _: BufferHandle, _: i32, _: i32) -> Vec<u8> {
                Vec::new()
            }
            fn set_buffer_data(&self, buffer: BufferHandle, offset: i32, data: &[u8]) {
                if self.log_set_buffer_data {
                    self.log("set_buffer_data", &[&buffer.as_raw(), &offset, &data]);
                }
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
                self.log("create_sync", &[&id, &strict]);
            }
            fn snapshot_buffer_for_readback(
                &self,
                buffer: BufferHandle,
                offset: usize,
                size: usize,
                sync_id: u64,
                on_retire: Box<dyn FnOnce(&[u8]) + Send>,
            ) -> bool {
                self.log("snapshot", &[&buffer.as_raw(), &offset, &size, &sync_id]);
                on_retire(&[]);
                true
            }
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
            fn flush_caches(&self) {}
        }
    }

    /// A stream to a [`DummyBackend`], and what that logs.
    fn dummy_stream(exclusive: bool) -> (Arc<BatchStream<DummyBackend>>, Receiver<String>) {
        let (events, log) = channel();
        let thread = RenderThread::new_backend(move || {
            let mut backend = DummyBackend::new(events, 0);
            backend.exclusive = exclusive;
            backend
        });
        (Arc::new(BatchStream::new(Arc::new(thread), true)), log)
    }

    /// Everything logged so far, including what is still in the batch.
    fn logged(stream: &BatchStream<DummyBackend>, log: &Receiver<String>) -> Vec<String> {
        stream.invoke(|_| {});
        log.try_iter().collect()
    }

    /// Call every method of a pipeline that has a `_mut` variant, with different values for
    /// all arguments that could be mixed up.
    #[allow(clippy::too_many_lines)]
    fn call_every_method<P: Pipeline>(
        pipeline: &P,
        [texture, other]: [&P::Texture; 2],
        sampler: &P::Sampler,
        program: &P::Program,
        images: &P::ImageArray,
        textures: &P::TextureArray,
    ) {
        const STAGE: ShaderStage = ShaderStage::Fragment;
        // Both halves of the handle matter, and so does the sign of the rest.
        let range = |n: i32| {
            let handle =
                BufferHandle::from_raw(0xFEDC_BA98_7654_3210 ^ u64::from(n.unsigned_abs()));
            BufferRange::with_write(handle, -n, i32::MAX - n, n % 2 == 1)
        };
        let handle = |n| range(n).handle;
        let region = |n: f32| Extents2DF::new(n, n + 0.25, n + 0.5, n + 0.75);
        let blend = |alpha| BlendDescriptor {
            enable: true,
            blend_constant: ColorF::new(0.1, 0.2, 0.3, alpha),
            color_op: BlendOp::Add,
            color_src_factor: BlendFactor::One,
            color_dst_factor: BlendFactor::Zero,
            alpha_op: BlendOp::Add,
            alpha_src_factor: BlendFactor::Zero,
            alpha_dst_factor: BlendFactor::One,
        };
        let stencil = |n| StencilTestDescriptor {
            test_enable: true,
            front_func: CompareOp::Less,
            front_s_fail: StencilOp::Keep,
            front_dp_pass: StencilOp::Zero,
            front_dp_fail: StencilOp::Keep,
            front_func_ref: n,
            front_func_mask: n + 1,
            front_mask: n + 2,
            back_func: CompareOp::Greater,
            back_s_fail: StencilOp::Zero,
            back_dp_pass: StencilOp::Keep,
            back_dp_fail: StencilOp::Zero,
            back_func_ref: n + 3,
            back_func_mask: n + 4,
            back_mask: n + 5,
        };

        // Twice, so that no index into an arena is always 0.
        for n in [1, 2] {
            let nf = if n == 1 { 1.0_f32 } else { 2.0_f32 };
            let nu = if n == 1 { 1_u32 } else { 2_u32 };
            pipeline.draw(n, 2, 3, 4);
            pipeline.draw_indexed(n, 2, 3, 4, 5);
            pipeline.draw_indirect(range(n));
            pipeline.draw_indirect_count(range(n), range(12), 13, 14);
            pipeline.draw_indexed_indirect(range(n));
            pipeline.draw_indexed_indirect_count(range(n), range(17), 18, 19);
            pipeline.draw_texture(texture, sampler, region(1.0), region(2.0));
            pipeline.dispatch_compute(n, 2, 3);
            pipeline.dispatch_compute_indirect(range(n));
            pipeline.begin_independent_compute_batch();
            pipeline.end_independent_compute_batch();
            pipeline.clear_render_target_color(n, 2, 3, 4, ColorF::new(0.1, 0.2, 0.3, 0.4));
            pipeline.clear_render_target_color(n, 2, 3, 4, ColorF::new(0.5, 0.6, 0.7, 0.8));
            pipeline.clear_render_target_depth_stencil(n, 2, 0.5, true, 3, 4);
            pipeline.clear_buffer(handle(n), 1, 2, 3);
            pipeline.copy_buffer(handle(n), handle(22), 23, 24, 25);
            pipeline.barrier();
            pipeline.command_buffer_barrier();
            pipeline.texture_barrier();
            pipeline.texture_barrier_tiled();
            pipeline.publish_buffer_writes();

            pipeline.set_program(program);
            pipeline.set_render_targets(&[Some(texture), None, Some(other)], Some(other));
            pipeline.set_render_targets(&[Some(texture); 9], None);
            pipeline.set_image(STAGE, n, texture);
            pipeline.set_image_array(STAGE, n, images);
            pipeline.set_image_array_separate(STAGE, n, images);
            pipeline.set_texture_and_sampler(STAGE, n, texture, Some(sampler));
            pipeline.set_texture_and_sampler(STAGE, n, other, None);
            pipeline.set_textures_and_samplers(
                STAGE,
                &[(n, texture, None), (6 + n, other, Some(sampler))],
            );
            pipeline.unbind_texture(STAGE, n);
            pipeline.set_texture_array(STAGE, n, textures);
            pipeline.set_texture_array_separate(STAGE, n, textures);
            pipeline.set_storage_buffers(&[BufferAssignment::new(n, range(1))]);
            pipeline.set_uniform_buffers(&[BufferAssignment::new(n, range(2))]);
            pipeline.set_transform_feedback_buffers(&[range(n), range(3)]);
            pipeline.set_index_buffer(range(n), IndexType::UInt);
            pipeline.set_vertex_attribs(&[VertexAttribDescriptor {
                buffer_index: n,
                offset: 2,
                is_zero: false,
                format: crate::Format::R8Unorm,
            }]);
            pipeline.set_vertex_buffers(&[VertexBufferDescriptor {
                buffer: range(n),
                stride: 2,
                divisor: 3,
            }]);

            pipeline.set_primitive_topology(if n == 1 {
                PrimitiveTopology::Triangles
            } else {
                PrimitiveTopology::Lines
            });
            pipeline.set_blend_state(n, blend(0.4));
            pipeline.set_blend_state(n, blend(0.5));
            pipeline.set_blend_state_advanced(AdvancedBlendDescriptor {
                op: AdvancedBlendOp::Zero,
                overlap: AdvancedBlendOverlap::Uncorrelated,
                src_pre_multiplied: true,
            });
            pipeline.set_depth_bias(PolygonModeMask::LINE, 0.1 * nf, 0.2, 0.3);
            pipeline.set_depth_clamp(n == 1);
            pipeline.set_depth_mode(if n == 1 {
                DepthMode::ZeroToOne
            } else {
                DepthMode::MinusOneToOne
            });
            pipeline.set_depth_test(DepthTestDescriptor {
                test_enable: n == 1,
                write_enable: false,
                func: CompareOp::Less,
            });
            pipeline.set_face_culling(n == 1, Face::Front);
            pipeline.set_front_face(if n == 1 {
                FrontFace::Clockwise
            } else {
                FrontFace::CounterClockwise
            });
            pipeline.set_alpha_test(n == 1, 0.5, CompareOp::Greater);
            pipeline.set_line_parameters(1.5 * nf, true);
            pipeline.set_logic_op_state(n == 1, LogicalOp::Copy);
            pipeline.set_multisample_state(MultisampleDescriptor {
                alpha_to_coverage_enable: n == 1,
                alpha_to_coverage_dither_enable: false,
                alpha_to_one_enable: true,
            });
            pipeline.set_patch_parameters(n, &[0.1, 0.2, 0.3, 0.4], &[0.5, 0.6]);
            pipeline.set_point_parameters(2.5 * nf, true, false, Origin::LowerLeft);
            pipeline.set_polygon_mode(
                if n == 1 {
                    PolygonMode::Fill
                } else {
                    PolygonMode::Line
                },
                PolygonMode::Line,
            );
            pipeline.set_primitive_restart(true, n);
            pipeline.set_rasterizer_discard(n == 1);
            pipeline.set_render_target_color_masks(&[nu, 2, 3]);
            pipeline.set_scissors(&[Rectangle::new(n, 2, 3, 4)]);
            pipeline.set_stencil_test(stencil(n));
            pipeline.set_stencil_test(stencil(10 * n));
            pipeline.set_user_clip_distance(n, true);
            pipeline.set_viewports(&[Viewport {
                region: Rectangle::new(0.1 * nf, 0.2, 0.3, 0.4),
                swizzle_x: ViewportSwizzle::PositiveX,
                swizzle_y: ViewportSwizzle::NegativeY,
                swizzle_z: ViewportSwizzle::PositiveZ,
                swizzle_w: ViewportSwizzle::PositiveW,
                depth_near: 0.5,
                depth_far: 0.6,
            }]);
        }
    }

    /// Call the methods of a texture that threads queue.
    fn call_texture_methods<T: Texture>(texture: &T, other: &T) {
        let (from, to) = (Extents2D::new(1, 2, 3, 4), Extents2D::new(5, 6, 7, 8));
        let range = BufferRange::with_write(BufferHandle::from_raw(9), 10, 11, true);
        texture.set_data(vec![1, 2, 3]);
        texture.set_data_slice(&[4, 5]);
        texture.copy_to(other, 1, 2);
        texture.copy_to_layer(other, 1, 2, 3, 4);
        texture.copy_to_region(other, from, to, true);
        texture.copy_to_region_srgb_to_linear(other, from, to, false);
        texture.copy_to_buffer(range, 1, 2, 3);
        texture.set_storage(range);
        texture.release();
    }

    #[test]
    fn render_cmd_size_is_at_most_24_bytes() {
        let size = size_of::<RenderCmd<DummyBackend>>();
        println!("RenderCmd: {size} bytes");
        assert!(size <= 24, "RenderCmd has {size} bytes");
        // Otherwise this would not need a form of its own.
        assert!(size_of::<RenderCmd<DummyBackend, Unpacked>>() > 24);
    }

    #[test]
    fn pipeline_mut_methods_invoked_when_renderer_provides_pipeline_mut() {
        for exclusive in [false, true] {
            // What the backend is supposed to get.
            let (events, log) = channel();
            let direct = DummyBackend::new(events, 0);
            let part = |id| direct.part(id);
            let textures = [&part(1), &part(2)];
            call_every_method(&direct, textures, &part(3), &part(4), &part(5), &part(6));
            let mut expected: Vec<String> = log.try_iter().collect();
            assert!(expected.len() > 120, "{} calls", expected.len());
            // It is bound already the second time.
            let binds = |calls: &[String]| {
                let bind = |call: &&String| call.starts_with("set_program");
                calls.iter().filter(bind).count()
            };
            assert_eq!(binds(&expected), 2);
            let repeated = expected.iter().rposition(|call| call == "set_program(#4)");
            expected.remove(repeated.expect("bound"));
            if exclusive {
                for call in &mut expected {
                    *call = call.replacen('(', "_mut(", 1);
                }
            }

            let (stream, log) = dummy_stream(exclusive);
            let part = |id| Arc::new(direct.part(id));
            let texture = |id| ThreadedTexture::with_stream(part(id), Arc::clone(&stream), 1, 1);
            call_every_method(
                &ThreadedPipeline::with_stream(Arc::clone(&stream)),
                [&texture(1), &texture(2)],
                &ThreadedSampler::with_stream(part(3), Arc::clone(&stream)),
                &ThreadedProgram::with_stream(part(4), Arc::clone(&stream)),
                &ThreadedImageArray::with_stream(part(5), Arc::clone(&stream)),
                &ThreadedTextureArray::with_stream(part(6), Arc::clone(&stream)),
            );
            assert_eq!(logged(&stream, &log), expected);
        }
    }

    #[test]
    fn commands_too_big_for_a_batch_arrive_intact() {
        let (events, log) = channel();
        let direct = DummyBackend::new(events, 0);
        call_texture_methods(&direct.part(1), &direct.part(2));
        let expected: Vec<String> = log.try_iter().collect();
        assert_eq!(expected.len(), 9);

        // They log to where the direct calls did.
        let (stream, _) = dummy_stream(false);
        let texture = |id| {
            let inner = Arc::new(direct.part(id));
            ThreadedTexture::with_stream(inner, Arc::clone(&stream), 1, 1)
        };
        call_texture_methods(&texture(1), &texture(2));
        assert_eq!(logged(&stream, &log), expected);
    }

    #[test]
    fn set_program_deduplicates_consecutive_same_arc() {
        let (stream, log) = dummy_stream(false);
        let (events, _) = channel();
        let backend = DummyBackend::new(events, 0);
        let pipeline = ThreadedPipeline::with_stream(Arc::clone(&stream));
        let create = |id| {
            let inner = Arc::new(backend.part(id));
            let weak = Arc::downgrade(&inner);
            (
                ThreadedProgram::with_stream(inner, Arc::clone(&stream)),
                weak,
            )
        };
        let queued = || stream.current.with(|cur| cur.batch.cmds.len());
        let bound = |ids: &[u64]| -> Vec<String> {
            ids.iter().map(|id| format!("set_program(#{id})")).collect()
        };

        let (a, weak_a) = create(1);
        let (b, weak_b) = create(2);
        for _ in 0..3 {
            pipeline.set_program(&a);
        }
        assert_eq!(queued(), 1, "bound once");
        pipeline.set_program(&b);
        pipeline.set_program(&b);
        pipeline.set_program(&a);
        assert_eq!(queued(), 3, "each change is queued");
        assert_eq!(logged(&stream, &log), bound(&[1, 2, 1]));

        // It is still bound in the next batch.
        pipeline.set_program(&a);
        assert_eq!(queued(), 0);

        // Dropping another program changes nothing, and frees that one.
        drop(b);
        pipeline.set_program(&a);
        assert_eq!(queued(), 1, "only the drop");
        assert_eq!(logged(&stream, &log), bound(&[]));
        assert_eq!(weak_b.strong_count(), 0);

        // Dropping the bound one frees it as well, and the next one is bound again.
        assert_eq!(weak_a.strong_count(), 2, "the proxy and the stream");
        drop(a);
        assert_eq!(stream.current.with(|cur| cur.shadow.last_program_id), 0);
        assert_eq!(logged(&stream, &log), bound(&[]));
        assert_eq!(weak_a.strong_count(), 0);
        let (c, weak_c) = create(3);
        pipeline.set_program(&c);
        assert_eq!(logged(&stream, &log), bound(&[3]));

        // Nothing holds it once the stream has shut down.
        stream.shutdown();
        drop(c);
        assert_eq!(weak_c.strong_count(), 0);
    }

    #[test]
    fn the_last_reference_to_a_program_is_dropped_on_the_render_thread() {
        let (stream, _) = dummy_stream(false);
        let (events, log) = channel();
        let program = |id| {
            let mut program = DummyBackend::new(events.clone(), id);
            program.log_drop = true;
            Arc::new(program)
        };
        let drops = || log.try_iter().collect::<Vec<_>>();

        // The proxy of a program can also drop it without going through the stream.
        let first = program(1);
        stream.push_set_program(1, &first);
        stream.flush();
        stream.thread().run(move |_| drop(first));
        stream.invoke(|_| {});
        assert_eq!(drops(), [] as [&str; 0], "the stream still has it");

        // Then the command that replaces it takes it to the render thread.
        stream.push_set_program(2, &program(2));
        assert_eq!(drops(), [] as [&str; 0], "still in the batch");
        stream.invoke(|_| {});
        assert_eq!(drops(), [r#"drop(#1, "gal-render")"#]);

        stream.shutdown();
        assert_eq!(drops(), [r#"drop(#2, "gal-render")"#]);
    }

    /// How long to run each part of the stress test.
    #[cfg(not(miri))]
    const STRESS_TIME: Duration = Duration::from_millis(200);

    /// Take the role of a busy producer away as often as possible, and check that the two
    /// threads are never inside at the same time.
    #[cfg(not(miri))]
    fn stress_handoff(fence: ProducerFence) {
        // Not atomic, so an overlap loses increments or tears the pair.
        let lock = ProducerLock::with_fence((0u64, 0u64), fence);
        let done = AtomicBool::new(false);
        let mut handoffs = 0;
        let bump = || {
            lock.with(|(a, b)| {
                assert_eq!(a, b);
                *a += 1;
                *b += 1;
            });
        };
        let produced = std::thread::scope(|scope| {
            let producer = scope.spawn(|| {
                let mut count = 0u64;
                while !done.load(Ordering::Relaxed) {
                    bump();
                    count += 1;
                }
                count
            });
            // Not a fixed number, as each one can take several time slices on a busy machine.
            let start = Instant::now();
            while start.elapsed() < STRESS_TIME {
                // Take the role away while the producer goes in and out.
                let backoff = Backoff::new();
                while lock.producer.load(Ordering::Relaxed) == 0 {
                    backoff.snooze();
                }
                bump();
                handoffs += 1;
            }
            done.store(true, Ordering::Relaxed);
            producer.join().expect("producer")
        });
        let total = produced + handoffs;
        lock.with(|value| assert_eq!(*value, (total, total)));
        assert_eq!(stats(&lock).1, handoffs, "each one took the role away");
    }

    /// Have a producer enter at the very moment its role is taken away, and check that at
    /// least one of the two threads always notices the other.
    #[cfg(not(miri))]
    fn stress_fence(fence: ProducerFence) {
        const ROUNDS: u64 = 500;
        let inside = CachePadded::new(AtomicU64::new(0));
        let gone = CachePadded::new(AtomicU64::new(0));
        let arrived = CachePadded::new(AtomicU64::new(0));
        // Wait until both threads have got here `count` times.
        let meet = |count: u64| {
            arrived.fetch_add(1, Ordering::AcqRel);
            let backoff = Backoff::new();
            while arrived.load(Ordering::Acquire) < 2 * count {
                backoff.snooze();
            }
        };
        let (entered, noticed) = std::thread::scope(|scope| {
            let producer = scope.spawn(|| {
                let enter = |round| {
                    meet(round);
                    // Is inside if it did not see that the role is gone.
                    fence.announce(&inside, round, &gone) != round
                };
                (1..=ROUNDS).map(enter).collect::<Vec<_>>()
            });
            let revoke = |round| {
                meet(round);
                for _ in 0..round % 16 {
                    std::hint::spin_loop();
                }
                gone.store(round, Ordering::SeqCst);
                fence.fence_producer();
                inside.load(Ordering::SeqCst) == round
            };
            let noticed = (1..=ROUNDS).map(revoke).collect::<Vec<_>>();
            (producer.join().expect("producer"), noticed)
        });
        let missed = entered.iter().zip(&noticed);
        let missed = missed.filter(|&(&entered, &noticed)| entered && !noticed);
        assert_eq!(missed.count(), 0, "entries that nobody noticed");
    }

    #[test]
    #[cfg(all(target_os = "linux", not(miri)))]
    fn producer_lock_linux_membarrier_stress_handoff() {
        let fence = ProducerFence::new();
        // Old kernels and some sandboxes do not have it.
        println!("membarrier available: {}", fence.membarrier);
        assert_eq!(fence.membarrier, membarrier(ProducerFence::BARRIER));
        let fallback = ProducerFence { membarrier: false };
        for fence in [fence, fallback] {
            let start = Instant::now();
            while start.elapsed() < STRESS_TIME {
                stress_fence(fence);
            }
            stress_handoff(fence);
        }
    }

    #[test]
    #[cfg(not(any(miri, target_os = "linux")))]
    fn producer_lock_portable_fence_stress_handoff() {
        let fence = ProducerFence::new();
        let start = Instant::now();
        while start.elapsed() < STRESS_TIME {
            stress_fence(fence);
        }
        stress_handoff(fence);
    }

    /// `FlushProcessWriteBuffers` interrupts the cores of all other running threads, which
    /// takes many times as long as a barrier on the calling thread alone.
    #[test]
    #[cfg(all(windows, not(miri)))]
    #[allow(unsafe_code)]
    fn taking_the_role_away_does_not_interrupt_other_threads_on_windows() {
        const CALLS: u32 = 100;

        #[link(name = "kernel32")]
        unsafe extern "system" {
            fn FlushProcessWriteBuffers();
        }
        let time = |call: &dyn Fn()| {
            let start = Instant::now();
            (0..CALLS).for_each(|_| call());
            start.elapsed()
        };
        let fence = ProducerFence::new();
        let done = AtomicBool::new(false);
        std::thread::scope(|scope| {
            for _ in 0..2 {
                scope.spawn(|| {
                    while !done.load(Ordering::Relaxed) {
                        std::hint::spin_loop();
                    }
                });
            }
            // The fastest of many, so being preempted does not matter.
            let (mut ours, mut flush) = (Duration::MAX, Duration::MAX);
            for _ in 0..200 {
                ours = ours.min(time(&|| fence.fence_producer()));
                // SAFETY: takes no arguments, has no preconditions, and cannot fail.
                flush = flush.min(time(&|| unsafe { FlushProcessWriteBuffers() }));
            }
            // Before the assertion, or the threads would never end if it fails.
            done.store(true, Ordering::Relaxed);
            assert!(ours * 3 < flush, "{ours:?} and {flush:?} for {CALLS} calls");
        });
    }

    #[test]
    fn non_strict_create_sync_after_readback_snapshot_ships_batch_immediately() {
        let (stream, rx) = dummy_stream(false);
        let sync = |id| Ok(format!("create_sync({id}, false)"));

        // Plain non-strict sync stays buffered in the active batch.
        stream.push_create_sync(1, false);
        assert!(
            !stream.current.with(|cur| cur.batch.is_empty()),
            "non-strict sync without readback snapshot should stay buffered"
        );
        stream.flush();
        assert_eq!(rx.recv_timeout(Duration::from_secs(5)), sync(1));

        // Readback snapshot followed by a non-strict sync ships immediately.
        stream.push(RenderCmd::SnapshotBufferForReadback {
            handle: BufferHandle::from_raw(7),
            offset: 0,
            size: 64,
            sync_id: 2,
            on_retire: Box::new(|_| {}),
        });
        assert!(stream.current.with(|cur| cur.batch.has_readback_snapshot()));
        stream.push_create_sync(2, false);
        assert!(
            stream
                .current
                .with(|cur| cur.batch.is_empty() && !cur.batch.has_readback_snapshot()),
            "batch with readback snapshot must ship immediately on non-strict create_sync"
        );
        assert_eq!(
            rx.recv_timeout(Duration::from_secs(5)),
            Ok("snapshot(7, 0, 64, 2)".to_owned())
        );
        assert_eq!(rx.recv_timeout(Duration::from_secs(5)), sync(2));

        // After recycling, a plain non-strict sync stays buffered again (`clear()` reset flag).
        stream.push_create_sync(3, false);
        assert!(
            !stream.current.with(|cur| cur.batch.is_empty()),
            "recycled batch must clear has_readback_snapshot"
        );
        stream.shutdown();
    }

    #[test]
    fn non_strict_create_sync_flushes_at_64_commands() {
        let (stream, rx) = dummy_stream(false);
        for _ in 0..(CREATE_SYNC_FLUSH_THRESHOLD - 1) {
            stream.push_packed(RenderCmd::UpdateCounters);
        }
        assert_eq!(
            stream.current.with(|cur| cur.batch.cmds.len()),
            CREATE_SYNC_FLUSH_THRESHOLD - 1
        );
        stream.push_create_sync(42, false);
        assert!(
            stream.current.with(|cur| cur.batch.is_empty()),
            "non-strict create_sync at >= 64 commands must ship immediately"
        );
        assert_eq!(
            rx.recv_timeout(Duration::from_secs(5)),
            Ok("create_sync(42, false)".to_owned())
        );
        stream.shutdown();
    }

    #[test]
    fn batch_backpressure_bounds_in_flight_batches_and_resumes() {
        const {
            assert!(MAX_IN_FLIGHT_BATCHES == 64);
            assert!(BATCH_BACKPRESSURE_RESUME_IN_FLIGHT == 48);
        }
        let (stream, _) = dummy_stream(false);
        let (started_tx, started_rx) = crossbeam::channel::bounded::<()>(1);
        let (release_tx, release_rx) = crossbeam::channel::bounded::<()>(1);
        stream.run(move |_| {
            let _ = started_tx.send(());
            let _ = release_rx.recv();
        });
        stream.flush();
        started_rx
            .recv_timeout(Duration::from_secs(5))
            .expect("render thread entered blocker");

        let producer_stream = Arc::clone(&stream);
        let batches_done = Arc::new(AtomicU64::new(0));
        let producer_done = Arc::clone(&batches_done);
        let total_batches = MAX_IN_FLIGHT_BATCHES + 2;
        let producer = std::thread::spawn(move || {
            for _ in 0..total_batches {
                for _ in 0..BATCH_CMD_FLUSH_THRESHOLD {
                    producer_stream.push_packed(RenderCmd::UpdateCounters);
                }
                producer_done.fetch_add(1, Ordering::Release);
            }
        });

        let deadline = Instant::now() + Duration::from_secs(5);
        while stream.shared.batch_bp.waiters.load(Ordering::Acquire) == 0 {
            assert!(
                Instant::now() < deadline,
                "producer never hit backpressure limit"
            );
            std::thread::sleep(Duration::from_millis(1));
        }
        assert!(
            batches_done.load(Ordering::Acquire) < MAX_IN_FLIGHT_BATCHES,
            "producer must pause once MAX_IN_FLIGHT_BATCHES are in flight"
        );

        let _ = release_tx.send(());
        producer.join().expect("producer resumed and completed");
        assert_eq!(batches_done.load(Ordering::Acquire), total_batches);
        stream.invoke(|_| {});
        assert_eq!(stream.shared.batch_bp.in_flight(), 0);
        stream.shutdown();
    }

    #[test]
    fn batch_backpressure_wakes_cleanly_on_shutdown() {
        let (stream, _) = dummy_stream(false);
        let (started_tx, started_rx) = crossbeam::channel::bounded::<()>(1);
        let (release_tx, release_rx) = crossbeam::channel::bounded::<()>(1);
        stream.run(move |_| {
            let _ = started_tx.send(());
            let _ = release_rx.recv();
        });
        stream.flush();
        started_rx
            .recv_timeout(Duration::from_secs(5))
            .expect("render thread entered blocker");

        let producer_stream = Arc::clone(&stream);
        let producer = std::thread::spawn(move || {
            for _ in 0..(MAX_IN_FLIGHT_BATCHES + 2) {
                for _ in 0..BATCH_CMD_FLUSH_THRESHOLD {
                    producer_stream.push_packed(RenderCmd::UpdateCounters);
                }
            }
        });

        let deadline = Instant::now() + Duration::from_secs(5);
        while stream.shared.batch_bp.waiters.load(Ordering::Acquire) == 0 {
            assert!(
                Instant::now() < deadline,
                "producer never entered backpressure wait"
            );
            std::thread::sleep(Duration::from_millis(1));
        }

        // Closing backpressure wakes the blocked producer immediately without deadlock,
        // even before `gal-render` is released.
        stream.finish();
        producer.join().expect("producer woke cleanly on finish");
        let _ = release_tx.send(());
        stream.shutdown();

        // Dropping an unexecuted batch after shutdown keeps in-flight accounting exact.
        let _ = stream.ship_batch(Box::new(CommandBatch::new()));
        assert_eq!(stream.shared.batch_bp.in_flight(), 0);
    }

    #[test]
    fn owned_buf_batch_bytes_trigger_should_flush_and_reset_on_clear() {
        let mut batch = CommandBatch::<DummyBackend>::new();
        assert!(!batch.should_flush());

        let half_usize = BATCH_BYTE_FLUSH_THRESHOLD / 2;
        let half = u32::try_from(half_usize).expect("threshold fits in u32");
        let payload = Arc::new(vec![0u8; BATCH_BYTE_FLUSH_THRESHOLD]);
        let _ = batch.push_owned_buf_batch(
            BufferHandle::from_raw(1),
            Arc::clone(&payload),
            &[(0, 0, half)],
        );
        assert_eq!(batch.owned_buf_bytes, half_usize);
        assert!(!batch.should_flush());

        let _ = batch.push_owned_buf_batch(BufferHandle::from_raw(1), payload, &[(0, 0, half)]);
        assert_eq!(batch.owned_buf_bytes, BATCH_BYTE_FLUSH_THRESHOLD);
        assert!(batch.should_flush());

        batch.clear();
        assert_eq!(batch.owned_buf_bytes, 0);
        assert!(!batch.should_flush());
    }

    #[test]
    fn present_backpressure_tightens_during_readback_and_relaxes_after_window() {
        const {
            assert!(MAX_QUEUED_PRESENTS == 2);
            assert!(MAX_QUEUED_PRESENTS_DURING_READBACK == 1);
            assert!(READBACK_PRESENT_BACKPRESSURE_WINDOW == 4);
        }
        let sig = Arc::new(PresentSignal::new());

        // Normal workload (no readback activity): 2 queued presents return immediately.
        let s1 = sig.next_seq();
        let s2 = sig.next_seq();
        assert_eq!((s1, s2), (1, 2));
        assert_eq!(sig.max_queued_for(s1), 2);
        assert_eq!(sig.max_queued_for(s2), 2);
        sig.wait_backpressure(s1);
        sig.wait_backpressure(s2);
        sig.notify_done(s2);

        // Readback activity at present_seq == 2 sets window through present_seq == 6.
        sig.note_readback_activity();
        assert_eq!(
            sig.readback_active_until_present.load(Ordering::Relaxed),
            s2 + READBACK_PRESENT_BACKPRESSURE_WINDOW
        );

        // Seq 3 (1 queued ahead of done=2) returns immediately.
        let s3 = sig.next_seq();
        assert_eq!(s3, 3);
        assert_eq!(sig.max_queued_for(s3), 1);
        sig.wait_backpressure(s3);

        // Seq 4 (2 queued ahead of done=2) must block until done >= 3 while active.
        let s4 = sig.next_seq();
        assert_eq!(s4, 4);
        assert_eq!(sig.max_queued_for(s4), 1);
        let (done_tx, done_rx) = channel();
        let sig_bg = Arc::clone(&sig);
        let waiter = std::thread::spawn(move || {
            sig_bg.wait_backpressure(s4);
            let _ = done_tx.send(());
        });
        assert!(
            done_rx.recv_timeout(Duration::from_millis(30)).is_err(),
            "active readback window must cap queued presents to 1"
        );
        sig.notify_done(s3);
        done_rx
            .recv_timeout(Duration::from_secs(5))
            .expect("waiter woke once in-flight presents dropped to 1");
        waiter.join().expect("waiter joined cleanly");

        // Advance through seq 5 and seq 6 (last present inside the active window).
        let s5 = sig.next_seq();
        let s6 = sig.next_seq();
        assert_eq!((s5, s6), (5, 6));
        assert_eq!(sig.max_queued_for(s5), 1);
        assert_eq!(sig.max_queued_for(s6), 1);
        sig.notify_done(s5);
        sig.wait_backpressure(s6);

        // Seq 7 exceeds `readback_active_until_present` (6): relaxes automatically
        // back to 2 queued presents (returns immediately with done == 5).
        let s7 = sig.next_seq();
        assert_eq!(s7, 7);
        assert_eq!(sig.max_queued_for(s7), 2);
        sig.wait_backpressure(s7);

        // Pushing a readback snapshot or entering `wait_sync_created` on `BatchStream`
        // both engage `readback_active_until_present`.
        let (stream, _rx) = dummy_stream(false);
        assert_eq!(
            stream
                .shared
                .present_sig
                .readback_active_until_present
                .load(Ordering::Relaxed),
            0
        );
        stream.push(RenderCmd::SnapshotBufferForReadback {
            handle: BufferHandle::from_raw(9),
            offset: 0,
            size: 64,
            sync_id: 1,
            on_retire: Box::new(|_| {}),
        });
        assert_eq!(
            stream
                .shared
                .present_sig
                .readback_active_until_present
                .load(Ordering::Relaxed),
            READBACK_PRESENT_BACKPRESSURE_WINDOW
        );
        let _ = stream.shared.present_sig.next_seq();
        stream.shared.sync_sig.notify_created(5);
        stream.wait_sync_created(5);
        assert_eq!(
            stream
                .shared
                .present_sig
                .readback_active_until_present
                .load(Ordering::Relaxed),
            1 + READBACK_PRESENT_BACKPRESSURE_WINDOW
        );
        stream.shutdown();
    }

    #[test]
    fn non_strict_create_sync_ships_after_readback_snapshot_256_cmd_boundary_split() {
        let (stream, rx) = dummy_stream(false);

        // Fill 255 commands so the readback snapshot lands as command #256 and
        // immediately auto-flushes the active batch before `CreateSync` arrives.
        for _ in 0..(BATCH_CMD_FLUSH_THRESHOLD - 1) {
            stream.push_packed(RenderCmd::UpdateCounters);
        }
        stream.push(RenderCmd::SnapshotBufferForReadback {
            handle: BufferHandle::from_raw(11),
            offset: 0,
            size: 64,
            sync_id: 10,
            on_retire: Box::new(|_| {}),
        });
        assert!(
            stream
                .current
                .with(|cur| cur.batch.is_empty() && cur.last_shipped_had_readback),
            "256-cmd auto-flush of readback snapshot must arm last_shipped_had_readback"
        );

        // The immediately following non-strict `CreateSync` lands in a fresh batch
        // yet must ship right away and clear `last_shipped_had_readback`.
        stream.push_create_sync(10, false);
        assert!(
            stream
                .current
                .with(|cur| cur.batch.is_empty() && !cur.last_shipped_had_readback),
            "non-strict create_sync after 256-cmd readback split must ship immediately"
        );
        assert_eq!(
            rx.recv_timeout(Duration::from_secs(5)),
            Ok("snapshot(11, 0, 64, 10)".to_owned())
        );
        assert_eq!(
            rx.recv_timeout(Duration::from_secs(5)),
            Ok("create_sync(10, false)".to_owned())
        );

        // A subsequent plain non-strict sync stays buffered again.
        stream.push_create_sync(11, false);
        assert!(
            !stream.current.with(|cur| cur.batch.is_empty()),
            "plain non-strict create_sync after cleared flag should stay buffered"
        );
        stream.shutdown();
    }

    #[test]
    fn batch_backpressure_tightens_during_readback_and_relaxes_after_window() {
        const {
            assert!(MAX_IN_FLIGHT_BATCHES_DURING_READBACK == 24);
            assert!(BATCH_BACKPRESSURE_RESUME_DURING_READBACK == 16);
        }

        let sig = PresentSignal::new();
        assert!(!sig.is_readback_active());
        sig.note_readback_activity();
        assert!(sig.is_readback_active());
        for _ in 0..(READBACK_PRESENT_BACKPRESSURE_WINDOW - 1) {
            let _ = sig.next_seq();
            assert!(sig.is_readback_active());
        }
        let _ = sig.next_seq();
        assert!(
            !sig.is_readback_active(),
            "readback-active window must relax after READBACK_PRESENT_BACKPRESSURE_WINDOW presents"
        );

        let (stream, _) = dummy_stream(false);
        let (started_tx, started_rx) = crossbeam::channel::bounded::<()>(1);
        let (release_tx, release_rx) = crossbeam::channel::bounded::<()>(1);
        stream.run(move |_| {
            let _ = started_tx.send(());
            let _ = release_rx.recv();
        });
        stream.flush();
        started_rx
            .recv_timeout(Duration::from_secs(5))
            .expect("render thread entered blocker");

        stream.shared.present_sig.note_readback_activity();
        assert!(stream.shared.present_sig.is_readback_active());

        let producer_stream = Arc::clone(&stream);
        let batches_done = Arc::new(AtomicU64::new(0));
        let producer_done = Arc::clone(&batches_done);
        let total_batches = MAX_IN_FLIGHT_BATCHES_DURING_READBACK + 2;
        let producer = std::thread::spawn(move || {
            for _ in 0..total_batches {
                for _ in 0..BATCH_CMD_FLUSH_THRESHOLD {
                    producer_stream.push_packed(RenderCmd::UpdateCounters);
                }
                producer_done.fetch_add(1, Ordering::Release);
            }
        });

        let deadline = Instant::now() + Duration::from_secs(5);
        while stream.shared.batch_bp.waiters.load(Ordering::Acquire) == 0 {
            assert!(
                Instant::now() < deadline,
                "producer never hit tightened readback batch backpressure limit"
            );
            std::thread::sleep(Duration::from_millis(1));
        }
        assert!(
            batches_done.load(Ordering::Acquire) < MAX_IN_FLIGHT_BATCHES_DURING_READBACK,
            "producer must pause once MAX_IN_FLIGHT_BATCHES_DURING_READBACK are in flight"
        );

        let _ = release_tx.send(());
        producer.join().expect("producer resumed and completed");
        assert_eq!(batches_done.load(Ordering::Acquire), total_batches);
        stream.invoke(|_| {});
        assert_eq!(stream.shared.batch_bp.in_flight(), 0);
        stream.shutdown();
    }

    #[test]
    fn coalesces_consecutive_set_buffer_data_uploads_for_same_handle() {
        let (events, log) = channel();
        let thread = RenderThread::new_backend(move || {
            let mut backend = DummyBackend::new(events, 0);
            backend.log_set_buffer_data = true;
            backend
        });
        let stream = Arc::new(BatchStream::new(Arc::new(thread), true));
        let buf_a = BufferHandle::from_raw(10);
        let buf_b = BufferHandle::from_raw(20);

        // 1. Contiguous same-handle `SetBufferData` uploads coalesce into ONE call.
        stream.with_current(|cur| {
            let b = &mut cur.batch;
            let s1 = b.push_bytes(&[1, 2, 3, 4]);
            b.cmds.push(RenderCmd::SetBufferData {
                buffer: buf_a,
                offset: 16,
                bytes: s1,
            });
            let s2 = b.push_bytes(&[5, 6, 7, 8]);
            b.cmds.push(RenderCmd::SetBufferData {
                buffer: buf_a,
                offset: 20,
                bytes: s2,
            });
            // 2. Overlapping same-handle upload merges in exact stream order.
            let s3 = b.push_bytes(&[99, 100]);
            b.cmds.push(RenderCmd::SetBufferData {
                buffer: buf_a,
                offset: 18,
                bytes: s3,
            });
            // 3. Different handle breaks coalescing cleanly.
            let s4 = b.push_bytes(&[42, 43]);
            b.cmds.push(RenderCmd::SetBufferData {
                buffer: buf_b,
                offset: 0,
                bytes: s4,
            });
            // 4. Subsequent contiguous upload on `buf_a` stays separate after `buf_b`.
            let s5 = b.push_bytes(&[7, 8]);
            b.cmds.push(RenderCmd::SetBufferData {
                buffer: buf_a,
                offset: 24,
                bytes: s5,
            });
        });

        let calls = logged(&stream, &log);
        assert_eq!(
            calls,
            [
                "set_buffer_data(10, 16, [1, 2, 99, 100, 5, 6, 7, 8])".to_owned(),
                "set_buffer_data(20, 0, [42, 43])".to_owned(),
                "set_buffer_data(10, 24, [7, 8])".to_owned(),
            ]
        );
        stream.shutdown();
    }
}
