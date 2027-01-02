// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! `Send + Sync` resource proxies over the batched `BatchStream` /
//! [`RenderThread`].
//!
//! Each wrapper holds the backend resource (`R::Texture`, `R::Program`, ... --
//! already `Send + Sync` per the GAL trait bounds) inside an [`Arc`] plus a
//! handle to the render thread (or shared batched stream), and implements the
//! corresponding GAL trait by shipping every operation to the render thread in
//! strict submission order. Mirrors the `Threaded*` resource classes in C#
//! `Ryujinx.Graphics.GAL.Multithreading`.

use std::any::{Any, TypeId};
use std::cell::RefCell;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, OnceLock, Weak};

use crossbeam::queue::ArrayQueue;

use super::batch_stream::{AsyncCounterSlot, BatchStream, RenderCmd};
use super::render_thread::RenderThread;
use crate::traits::{
    BackendRenderer, CounterEvent, CounterPollState, ImageArray, Program, Sampler, Texture,
    TextureArray,
};
use crate::types::{Extents2D, Rectangle};
use crate::{BufferRange, ProgramLinkStatus, TextureCreateInfo};

/// Routing target for a resource proxy: either the renderer's shared
/// [`BatchStream`] (strictly ordered with pipeline commands, zero per-op
/// allocations) or a standalone [`RenderThread`] (used by direct unit tests).
enum DispatchTarget<R: BackendRenderer + 'static> {
    Stream(Arc<BatchStream<R>>),
    Thread(Arc<RenderThread<R>>),
}

impl<R: BackendRenderer + 'static> Clone for DispatchTarget<R> {
    fn clone(&self) -> Self {
        match self {
            Self::Stream(s) => Self::Stream(Arc::clone(s)),
            Self::Thread(t) => Self::Thread(Arc::clone(t)),
        }
    }
}

impl<R: BackendRenderer + 'static> DispatchTarget<R> {
    #[inline]
    fn direct_reads_safe(&self) -> bool {
        match self {
            Self::Stream(s) => s.direct_reads_safe(),
            Self::Thread(_) => false,
        }
    }

    #[inline]
    fn is_closed(&self) -> bool {
        match self {
            Self::Stream(s) => s.thread().is_closed(),
            Self::Thread(t) => t.is_closed(),
        }
    }

    #[inline]
    fn run<F>(&self, command: F)
    where
        F: FnOnce(&mut R) + Send + 'static,
    {
        match self {
            Self::Stream(s) => s.run(command),
            Self::Thread(t) => t.run(command),
        }
    }

    #[inline]
    fn invoke_tagged<T, F>(&self, site: u8, command: F) -> T
    where
        F: FnOnce(&mut R) -> T + Send + 'static,
        T: Send + 'static,
    {
        match self {
            Self::Stream(s) => s.invoke_tagged(site, command),
            Self::Thread(t) => t.invoke(command),
        }
    }
}

/// A render-thread-backed texture proxy.
pub struct ThreadedTexture<R: BackendRenderer + 'static> {
    inner: Option<Arc<R::Texture>>,
    target: DispatchTarget<R>,
    width: i32,
    height: i32,
}

impl<R: BackendRenderer + 'static> ThreadedTexture<R> {
    /// Wrap a backend texture (with its cached dimensions) + the render thread.
    #[must_use]
    pub const fn new(
        inner: Arc<R::Texture>,
        thread: Arc<RenderThread<R>>,
        width: i32,
        height: i32,
    ) -> Self {
        Self {
            inner: Some(inner),
            target: DispatchTarget::Thread(thread),
            width,
            height,
        }
    }

    /// Wrap a backend texture sharing the renderer's batched command stream.
    #[must_use]
    pub(crate) const fn with_stream(
        inner: Arc<R::Texture>,
        stream: Arc<BatchStream<R>>,
        width: i32,
        height: i32,
    ) -> Self {
        Self {
            inner: Some(inner),
            target: DispatchTarget::Stream(stream),
            width,
            height,
        }
    }

    /// The underlying backend texture (for binding it inside render-thread
    /// commands).
    ///
    /// # Panics
    ///
    /// Never panics before `Drop` runs.
    #[must_use]
    pub const fn inner(&self) -> &Arc<R::Texture> {
        self.inner
            .as_ref()
            .expect("ThreadedTexture used after drop")
    }
}

impl<R: BackendRenderer + 'static> Drop for ThreadedTexture<R> {
    fn drop(&mut self) {
        if let Some(inner) = self.inner.take() {
            match &self.target {
                DispatchTarget::Stream(s) => s.push(RenderCmd::DropTexture(inner)),
                DispatchTarget::Thread(t) => t.run(move |_| drop(inner)),
            }
        }
    }
}

impl<R: BackendRenderer + 'static> Texture for ThreadedTexture<R> {
    fn width(&self) -> i32 {
        self.width
    }

    fn height(&self) -> i32 {
        self.height
    }

    fn set_data(&self, data: Vec<u8>) {
        let inner = Arc::clone(self.inner());
        match &self.target {
            DispatchTarget::Stream(s) => s.push(RenderCmd::TextureSetData {
                texture: inner,
                data,
            }),
            DispatchTarget::Thread(t) => t.run(move |_| inner.set_data(data)),
        }
    }

    fn has_storage_usage(&self) -> bool {
        self.inner().has_storage_usage()
    }

    fn has_unrestricted_views(&self) -> bool {
        self.inner().has_unrestricted_views()
    }

    fn is_system_memory(&self) -> bool {
        self.inner().is_system_memory()
    }

    fn supports_clear_zero(&self) -> bool {
        self.inner().supports_clear_zero()
    }

    fn clear_zero(&self) -> bool {
        if !self.inner().supports_clear_zero() {
            return false;
        }
        let inner = Arc::clone(self.inner());
        match &self.target {
            DispatchTarget::Stream(s) => s.push(RenderCmd::TextureClearZero(inner)),
            DispatchTarget::Thread(t) => t.run(move |_| {
                let _ = inner.clear_zero();
            }),
        }
        true
    }

    fn set_data_slice(&self, data: &[u8]) {
        let inner = Arc::clone(self.inner());
        match &self.target {
            DispatchTarget::Stream(s) => s.with_batch(|batch| {
                let bytes = batch.push_bytes(data);
                batch.cmds.push(RenderCmd::TextureSetDataSlice {
                    texture: inner,
                    bytes,
                });
            }),
            DispatchTarget::Thread(t) => {
                let owned = data.to_vec();
                t.run(move |_| inner.set_data(owned));
            }
        }
    }

    fn set_data_layer_level(&self, data: Vec<u8>, layer: i32, level: i32) {
        let inner = Arc::clone(self.inner());
        self.target
            .run(move |_| inner.set_data_layer_level(data, layer, level));
    }

    fn set_data_region(&self, data: Vec<u8>, layer: i32, level: i32, region: Rectangle<i32>) {
        let inner = Arc::clone(self.inner());
        self.target
            .run(move |_| inner.set_data_region(data, layer, level, region));
    }

    fn upload_sparse_regions(&self, regions: Vec<(i32, i32, Rectangle<i32>, Vec<u8>)>) {
        let inner = Arc::clone(self.inner());
        self.target
            .run(move |_| inner.upload_sparse_regions(regions));
    }

    fn unbind_sparse_regions(&self, regions: Vec<(i32, i32, Rectangle<i32>)>) {
        let inner = Arc::clone(self.inner());
        self.target
            .run(move |_| inner.unbind_sparse_regions(regions));
    }

    fn take_failed_sparse_regions(&self) -> Vec<(i32, i32, Rectangle<i32>)> {
        self.inner().take_failed_sparse_regions()
    }

    fn get_data(&self) -> Vec<u8> {
        let inner = Arc::clone(self.inner());
        self.target.invoke_tagged(1, move |_| inner.get_data())
    }

    fn get_data_layer_level(&self, layer: i32, level: i32) -> Vec<u8> {
        let inner = Arc::clone(self.inner());
        self.target
            .invoke_tagged(1, move |_| inner.get_data_layer_level(layer, level))
    }

    fn copy_to(&self, dest: &Self, first_layer: i32, first_level: i32) {
        let src = Arc::clone(self.inner());
        let target_tex = Arc::clone(dest.inner());
        match &self.target {
            DispatchTarget::Stream(s) => s.push(RenderCmd::TextureCopyTo {
                src,
                dst: target_tex,
                first_layer,
                first_level,
            }),
            DispatchTarget::Thread(t) => {
                t.run(move |_| src.copy_to(&target_tex, first_layer, first_level));
            }
        }
    }

    fn copy_to_layer(
        &self,
        dest: &Self,
        src_layer: i32,
        dst_layer: i32,
        src_level: i32,
        dst_level: i32,
    ) {
        let src = Arc::clone(self.inner());
        let target_tex = Arc::clone(dest.inner());
        match &self.target {
            DispatchTarget::Stream(s) => s.push(RenderCmd::TextureCopyToLayer {
                src,
                dst: target_tex,
                src_layer,
                dst_layer,
                src_level,
                dst_level,
            }),
            DispatchTarget::Thread(t) => t.run(move |_| {
                src.copy_to_layer(&target_tex, src_layer, dst_layer, src_level, dst_level);
            }),
        }
    }

    fn copy_to_region(
        &self,
        dest: &Self,
        src_region: Extents2D,
        dst_region: Extents2D,
        linear_filter: bool,
    ) {
        let src = Arc::clone(self.inner());
        let target_tex = Arc::clone(dest.inner());
        match &self.target {
            DispatchTarget::Stream(s) => s.push(RenderCmd::TextureCopyToRegion {
                src,
                dst: target_tex,
                src_region,
                dst_region,
                linear_filter,
            }),
            DispatchTarget::Thread(t) => {
                t.run(move |_| {
                    src.copy_to_region(&target_tex, src_region, dst_region, linear_filter);
                });
            }
        }
    }

    fn copy_to_region_srgb_to_linear(
        &self,
        dest: &Self,
        src_region: Extents2D,
        dst_region: Extents2D,
        linear_filter: bool,
    ) {
        let src = Arc::clone(self.inner());
        let target_tex = Arc::clone(dest.inner());
        match &self.target {
            DispatchTarget::Stream(s) => s.push(RenderCmd::TextureCopyToRegionSrgbToLinear {
                src,
                dst: target_tex,
                src_region,
                dst_region,
                linear_filter,
            }),
            DispatchTarget::Thread(t) => {
                t.run(move |_| {
                    src.copy_to_region_srgb_to_linear(
                        &target_tex,
                        src_region,
                        dst_region,
                        linear_filter,
                    );
                });
            }
        }
    }

    fn copy_to_buffer(&self, range: BufferRange, layer: i32, level: i32, stride: i32) {
        let src = Arc::clone(self.inner());
        match &self.target {
            DispatchTarget::Stream(s) => s.push(RenderCmd::TextureCopyToBuffer {
                src,
                range,
                layer,
                level,
                stride,
            }),
            DispatchTarget::Thread(t) => {
                t.run(move |_| src.copy_to_buffer(range, layer, level, stride));
            }
        }
    }

    fn supports_copy_from_buffer(&self) -> bool {
        self.inner().supports_copy_from_buffer()
    }

    fn copy_from_buffer(&self, src: BufferRange, layer: i32, level: i32, row_stride: i32) {
        let dst = Arc::clone(self.inner());
        match &self.target {
            DispatchTarget::Stream(s) => s.push(RenderCmd::TextureCopyFromBuffer {
                dst,
                src,
                layer,
                level,
                row_stride,
            }),
            DispatchTarget::Thread(t) => {
                t.run(move |_| dst.copy_from_buffer(src, layer, level, row_stride));
            }
        }
    }

    fn create_view(&self, info: TextureCreateInfo, first_layer: i32, first_level: i32) -> Self {
        let (width, height) = (info.width, info.height);
        let inner = Arc::clone(self.inner());
        let view = if self.target.direct_reads_safe() {
            inner.create_view(info, first_layer, first_level)
        } else {
            self.target.invoke_tagged(8, move |_| {
                inner.create_view(info, first_layer, first_level)
            })
        };
        Self {
            inner: Some(Arc::new(view)),
            target: self.target.clone(),
            width,
            height,
        }
    }

    fn set_storage(&self, buffer: BufferRange) {
        let texture = Arc::clone(self.inner());
        match &self.target {
            DispatchTarget::Stream(s) => s.push(RenderCmd::TextureSetStorage { texture, buffer }),
            DispatchTarget::Thread(t) => t.run(move |_| texture.set_storage(buffer)),
        }
    }

    fn release(&self) {
        let texture = Arc::clone(self.inner());
        match &self.target {
            DispatchTarget::Stream(s) => s.push(RenderCmd::TextureRelease(texture)),
            DispatchTarget::Thread(t) => t.run(move |_| texture.release()),
        }
    }
}

/// A render-thread-backed sampler proxy.
pub struct ThreadedSampler<R: BackendRenderer + 'static> {
    inner: Option<Arc<R::Sampler>>,
    target: DispatchTarget<R>,
}

impl<R: BackendRenderer + 'static> ThreadedSampler<R> {
    /// Wrap a backend sampler + the render thread.
    #[must_use]
    pub const fn new(inner: Arc<R::Sampler>, thread: Arc<RenderThread<R>>) -> Self {
        Self {
            inner: Some(inner),
            target: DispatchTarget::Thread(thread),
        }
    }

    /// Wrap a backend sampler sharing the renderer's batched command stream.
    #[must_use]
    pub(crate) const fn with_stream(inner: Arc<R::Sampler>, stream: Arc<BatchStream<R>>) -> Self {
        Self {
            inner: Some(inner),
            target: DispatchTarget::Stream(stream),
        }
    }

    /// The underlying backend sampler.
    ///
    /// # Panics
    ///
    /// Never panics before `Drop` runs.
    #[must_use]
    pub const fn inner(&self) -> &Arc<R::Sampler> {
        self.inner
            .as_ref()
            .expect("ThreadedSampler used after drop")
    }
}

impl<R: BackendRenderer + 'static> Drop for ThreadedSampler<R> {
    fn drop(&mut self) {
        if let Some(inner) = self.inner.take() {
            match &self.target {
                DispatchTarget::Stream(s) => s.push(RenderCmd::DropSampler(inner)),
                DispatchTarget::Thread(t) => t.run(move |_| drop(inner)),
            }
        }
    }
}

impl<R: BackendRenderer + 'static> Sampler for ThreadedSampler<R> {}

/// Monotonic unique identifier generator for [`ThreadedProgram`] proxies
/// (`0` is reserved as the sentinel for "no program bound").
static NEXT_THREADED_PROGRAM_ID: AtomicU64 = AtomicU64::new(1);

/// A render-thread-backed program proxy.
pub struct ThreadedProgram<R: BackendRenderer + 'static> {
    inner: Option<Arc<R::Program>>,
    id: u64,
    target: DispatchTarget<R>,
}

impl<R: BackendRenderer + 'static> ThreadedProgram<R> {
    /// Wrap a backend program + the render thread.
    #[must_use]
    pub fn new(inner: Arc<R::Program>, thread: Arc<RenderThread<R>>) -> Self {
        Self {
            inner: Some(inner),
            id: NEXT_THREADED_PROGRAM_ID.fetch_add(1, Ordering::Relaxed),
            target: DispatchTarget::Thread(thread),
        }
    }

    /// Wrap a backend program sharing the renderer's batched command stream.
    #[must_use]
    pub(crate) fn with_stream(inner: Arc<R::Program>, stream: Arc<BatchStream<R>>) -> Self {
        Self {
            inner: Some(inner),
            id: NEXT_THREADED_PROGRAM_ID.fetch_add(1, Ordering::Relaxed),
            target: DispatchTarget::Stream(stream),
        }
    }

    /// Monotonic non-zero identifier for producer-side deduplication without
    /// retaining an extra `Arc` reference on the producer thread.
    #[inline]
    #[must_use]
    pub const fn id(&self) -> u64 {
        self.id
    }

    /// The underlying backend program.
    ///
    /// # Panics
    ///
    /// Never panics before `Drop` runs.
    #[must_use]
    pub const fn inner(&self) -> &Arc<R::Program> {
        self.inner
            .as_ref()
            .expect("ThreadedProgram used after drop")
    }
}

impl<R: BackendRenderer + 'static> Drop for ThreadedProgram<R> {
    fn drop(&mut self) {
        if let Some(inner) = self.inner.take() {
            match &self.target {
                DispatchTarget::Stream(s) => s.push_drop_program(self.id, inner),
                DispatchTarget::Thread(t) => t.run(move |_| drop(inner)),
            }
        }
    }
}

impl<R: BackendRenderer + 'static> Program for ThreadedProgram<R> {
    fn check_program_link(&self, blocking: bool) -> ProgramLinkStatus {
        if self.target.direct_reads_safe() {
            return self.inner().check_program_link(blocking);
        }
        let inner = Arc::clone(self.inner());
        self.target
            .invoke_tagged(9, move |_| inner.check_program_link(blocking))
    }

    fn get_binary(&self) -> Vec<u8> {
        if self.target.direct_reads_safe() {
            return self.inner().get_binary();
        }
        let inner = Arc::clone(self.inner());
        self.target.invoke_tagged(9, move |_| inner.get_binary())
    }

    fn ubo_used_sizes(&self) -> Option<&[u32]> {
        self.inner().ubo_used_sizes()
    }

    fn shared_mem_scratch_stride_bytes(&self) -> u64 {
        self.inner().shared_mem_scratch_stride_bytes()
    }

    fn prewarm_compute_pipeline(&self) {
        if self.target.direct_reads_safe() {
            self.inner().prewarm_compute_pipeline();
        }
    }

    fn prewarm_compute_pipeline_background(&self) {
        if self.target.direct_reads_safe() {
            self.inner().prewarm_compute_pipeline_background();
        }
    }

    fn prewarm_graphics_pipeline(&self, samples: u32) {
        if self.target.direct_reads_safe() {
            self.inner().prewarm_graphics_pipeline(samples);
        }
    }

    fn prewarm_graphics_pipeline_background(&self, samples: u32) {
        if self.target.direct_reads_safe() {
            self.inner().prewarm_graphics_pipeline_background(samples);
        }
    }

    fn as_any(&self) -> &dyn core::any::Any {
        self
    }
}

/// Lock-free recycle pool for [`AsyncCounterSlot`] allocations on thread-safe
/// backends.
pub(crate) type CounterSlotPool<R> = Arc<ArrayQueue<AsyncCounterSlot<R>>>;

/// Lock-free recycle pool for whole `Arc<ThreadedCounterEvent<R>>` handles on
/// thread-safe backends.
///
/// `ThreadedRenderer::stop_render_thread` drains this queue on shutdown and
/// [`CounterEvent::recycle`] refuses to re-enqueue after the render
/// thread closes, so holding `Option<CounterEventPool<R>>` directly avoids
/// per-recycle `Weak::upgrade` CAS loops with zero reference cycles.
pub(crate) type CounterEventPool<R> = Arc<ArrayQueue<Arc<ThreadedCounterEvent<R>>>>;

/// Per-thread free-list capacity for recycled `Arc<ThreadedCounterEvent<R>>`
/// handles, avoiding shared `ArrayQueue` atomic CAS traffic on the hot
/// `GPU.MainThread` counter report/recycle path.
const COUNTER_EVENT_TLS_CAP: usize = 2048;

/// Type-erased, pool-tagged thread-local cache of recycled counter events.
///
/// Storing `Arc<dyn Any + Send + Sync>` performs an unsized coercion with zero
/// heap allocations and zero atomic operations; tagging by `(TypeId, pool_addr)`
/// prevents cross-session reuse and allows deterministic teardown cleanup.
struct TlsCounterCache {
    owner_type: Option<TypeId>,
    owner_pool: usize,
    is_closed: fn(&Arc<dyn Any + Send + Sync>) -> bool,
    items: Vec<Arc<dyn Any + Send + Sync>>,
}

fn always_closed(_: &Arc<dyn Any + Send + Sync>) -> bool {
    true
}

fn is_counter_event_closed<R: BackendRenderer + 'static>(any: &Arc<dyn Any + Send + Sync>) -> bool {
    any.downcast_ref::<ThreadedCounterEvent<R>>()
        .is_none_or(|ev| ev.target.is_closed())
}

thread_local! {
    static COUNTER_EVENT_TLS: RefCell<TlsCounterCache> = const {
        RefCell::new(TlsCounterCache {
            owner_type: None,
            owner_pool: 0,
            is_closed: always_closed,
            items: Vec::new(),
        })
    };
}

/// Pops a recycled `Arc<ThreadedCounterEvent<R>>` from the calling thread's
/// local free-list when owned by `event_pool` (zero atomic CAS ops).
#[inline]
pub(crate) fn pop_tls_counter_event<R: BackendRenderer + 'static>(
    event_pool: &CounterEventPool<R>,
) -> Option<Arc<ThreadedCounterEvent<R>>> {
    let pool_addr = Arc::as_ptr(event_pool).addr();
    let ty = TypeId::of::<R>();
    COUNTER_EVENT_TLS.with(|cell| {
        let mut cache = cell.borrow_mut();
        if cache.owner_pool == pool_addr && cache.owner_type == Some(ty) {
            return cache
                .items
                .pop()
                .and_then(|any| any.downcast::<ThreadedCounterEvent<R>>().ok());
        }
        // Drop stale entries belonging to a previously shut-down renderer.
        if cache
            .items
            .first()
            .is_some_and(|first| (cache.is_closed)(first))
        {
            cache.items.clear();
            cache.owner_type = None;
            cache.owner_pool = 0;
        }
        None
    })
}

/// Pushes a reset `Arc<ThreadedCounterEvent<R>>` into the calling thread's
/// local free-list (up to `COUNTER_EVENT_TLS_CAP`), returning `Err(ev)` if
/// the thread-local cache is full or owned by a different live renderer so the
/// caller can fall back to the shared `CounterEventPool`.
#[inline]
fn push_tls_counter_event<R: BackendRenderer + 'static>(
    pool_addr: usize,
    ev: Arc<ThreadedCounterEvent<R>>,
) -> Result<(), Arc<ThreadedCounterEvent<R>>> {
    let ty = TypeId::of::<R>();
    COUNTER_EVENT_TLS.with(|cell| {
        let mut cache = cell.borrow_mut();
        let matches_owner = cache.owner_pool == pool_addr && cache.owner_type == Some(ty);
        if !matches_owner {
            if !cache.items.is_empty()
                && !cache
                    .items
                    .first()
                    .is_some_and(|first| (cache.is_closed)(first))
            {
                return Err(ev);
            }
            cache.items.clear();
            cache.owner_type = Some(ty);
            cache.owner_pool = pool_addr;
            cache.is_closed = is_counter_event_closed::<R>;
        }
        if cache.items.len() >= COUNTER_EVENT_TLS_CAP {
            return Err(ev);
        }
        let erased: Arc<dyn Any + Send + Sync> = ev;
        cache.items.push(erased);
        Ok(())
    })
}

/// Drops any thread-local recycled counter events belonging to `event_pool` on
/// the calling thread (called during `ThreadedRenderer::stop_render_thread`).
pub(crate) fn clear_tls_counter_events<R: BackendRenderer + 'static>(
    event_pool: &CounterEventPool<R>,
) {
    let pool_addr = Arc::as_ptr(event_pool).addr();
    let ty = TypeId::of::<R>();
    let _ = COUNTER_EVENT_TLS.try_with(|cell| {
        let mut cache = cell.borrow_mut();
        if cache.owner_pool == pool_addr && cache.owner_type == Some(ty) {
            cache.items.clear();
            cache.owner_type = None;
            cache.owner_pool = 0;
        }
    });
}

/// A render-thread-backed counter-event proxy.
pub struct ThreadedCounterEvent<R: BackendRenderer + 'static> {
    slot: Option<AsyncCounterSlot<R>>,
    invalid: AtomicBool,
    /// When `true`, `slot` is shared across sibling handles created via
    /// [`CounterEvent::share_pending`], so `invalid()` / `set_invalid()` only
    /// touch `self.invalid` and never poison siblings' inner counter event.
    shared_slot: AtomicBool,
    target: DispatchTarget<R>,
    slot_pool: Option<CounterSlotPool<R>>,
    event_pool: Option<CounterEventPool<R>>,
}

impl<R: BackendRenderer + 'static> ThreadedCounterEvent<R> {
    /// Wrap a backend counter event + the render thread.
    #[must_use]
    pub fn new(inner: R::CounterEvent, thread: Arc<RenderThread<R>>) -> Self {
        let invalid = inner.invalid();
        let slot = Arc::new(OnceLock::new());
        let _ = slot.set(inner);
        Self {
            slot: Some(slot),
            invalid: AtomicBool::new(invalid),
            shared_slot: AtomicBool::new(false),
            target: DispatchTarget::Thread(thread),
            slot_pool: None,
            event_pool: None,
        }
    }

    /// Wrap an asynchronously-populated counter slot sharing the renderer's
    /// batched command stream and optional slot recycle pool.
    #[must_use]
    pub(crate) const fn from_slot(
        slot: AsyncCounterSlot<R>,
        stream: Arc<BatchStream<R>>,
        slot_pool: Option<CounterSlotPool<R>>,
    ) -> Self {
        Self {
            slot: Some(slot),
            invalid: AtomicBool::new(false),
            shared_slot: AtomicBool::new(false),
            target: DispatchTarget::Stream(stream),
            slot_pool,
            event_pool: None,
        }
    }

    /// Wrap an asynchronously-populated counter slot sharing the renderer's
    /// batched command stream, slot pool, and whole-`Arc` event recycle pool.
    #[must_use]
    #[allow(clippy::needless_pass_by_value)]
    pub(crate) fn from_slot_pooled(
        slot: AsyncCounterSlot<R>,
        stream: Arc<BatchStream<R>>,
        slot_pool: Option<CounterSlotPool<R>>,
        event_pool: Weak<ArrayQueue<Arc<Self>>>,
    ) -> Self {
        Self {
            slot: Some(slot),
            invalid: AtomicBool::new(false),
            shared_slot: AtomicBool::new(false),
            target: DispatchTarget::Stream(stream),
            slot_pool,
            event_pool: event_pool.upgrade(),
        }
    }

    /// Shared async counter slot.
    ///
    /// # Panics
    ///
    /// Never panics before `Drop` runs.
    #[must_use]
    pub(crate) const fn slot(&self) -> &AsyncCounterSlot<R> {
        self.slot
            .as_ref()
            .expect("ThreadedCounterEvent used after drop")
    }

    /// The underlying backend counter event (must already be initialized on the
    /// render thread).
    ///
    /// # Panics
    ///
    /// Panics if used after drop or before the render thread has created it.
    #[must_use]
    pub fn inner(&self) -> &R::CounterEvent {
        self.slot()
            .get()
            .expect("ThreadedCounterEvent not yet materialized on render thread")
    }
}

impl<R: BackendRenderer + 'static> Drop for ThreadedCounterEvent<R> {
    fn drop(&mut self) {
        if let Some(mut slot) = self.slot.take() {
            if self.target.direct_reads_safe() {
                // Thread-safe backends (Vulkan) can release and recycle the
                // slot directly on the caller thread, avoiding per-counter
                // `RenderCmd::DropCounter` commands and `Arc<OnceLock<_>>`
                // heap churn.
                if let Some(pool) = self.slot_pool.as_ref() {
                    if let Some(cell) = Arc::get_mut(&mut slot) {
                        let _ = cell.take();
                        let _ = pool.push(slot);
                    }
                }
                return;
            }
            match &self.target {
                DispatchTarget::Stream(s) => s.push(RenderCmd::DropCounter(slot)),
                DispatchTarget::Thread(t) => t.run(move |_| drop(slot)),
            }
        }
    }
}

impl<R: BackendRenderer + 'static> CounterEvent for ThreadedCounterEvent<R> {
    fn invalid(&self) -> bool {
        if self.invalid.load(Ordering::Acquire) {
            return true;
        }
        if self.shared_slot.load(Ordering::Acquire) {
            return false;
        }
        if self.target.direct_reads_safe() {
            if let Some(ev) = self.slot().get() {
                return ev.invalid();
            }
            return false;
        }
        let slot = Arc::clone(self.slot());
        self.target
            .invoke_tagged(3, move |_| slot.get().is_some_and(CounterEvent::invalid))
    }

    fn set_invalid(&self, value: bool) {
        self.invalid.store(value, Ordering::Release);
        if self.shared_slot.load(Ordering::Acquire) {
            return;
        }
        if self.target.direct_reads_safe() {
            if let Some(ev) = self.slot().get() {
                ev.set_invalid(value);
            }
            return;
        }
        let slot = Arc::clone(self.slot());
        match &self.target {
            DispatchTarget::Stream(s) => s.push(RenderCmd::CounterSetInvalid { slot, value }),
            DispatchTarget::Thread(t) => t.run(move |_| {
                if let Some(ev) = slot.get() {
                    ev.set_invalid(value);
                }
            }),
        }
    }

    fn reserve_for_host_access(&self) -> bool {
        if self.target.direct_reads_safe() {
            if let Some(ev) = self.slot().get() {
                return ev.reserve_for_host_access();
            }
        }
        let slot = Arc::clone(self.slot());
        self.target.invoke_tagged(3, move |_| {
            slot.get()
                .is_some_and(CounterEvent::reserve_for_host_access)
        })
    }

    fn flush(&self) {
        if self.target.direct_reads_safe() {
            // The render thread has recorded the query already, so whatever else is
            // queued there does not affect the result. The backend submits the
            // query itself if that is still to be done, as for `wait_sync`.
            if let Some(ev) = self.slot().get() {
                if ev.poll_result().is_none() {
                    ev.flush();
                }
                return;
            }
        }
        let slot = Arc::clone(self.slot());
        self.target.invoke_tagged(2, move |_| {
            if let Some(ev) = slot.get() {
                ev.flush();
            }
        });
    }

    fn poll_result(&self) -> Option<u64> {
        if self.target.direct_reads_safe() {
            // Lock-free fast path on thread-safe backends (Vulkan): if the
            // render thread hasn't recorded the query yet, the GPU certainly
            // hasn't finished it, so `None` avoids any stall or round-trip.
            return self.slot().get().and_then(CounterEvent::poll_result);
        }
        let slot = Arc::clone(self.slot());
        self.target
            .invoke_tagged(3, move |_| slot.get().and_then(CounterEvent::poll_result))
    }

    fn poll_if_valid(&self) -> CounterPollState {
        if self.invalid.load(Ordering::Acquire) {
            return CounterPollState::Invalid;
        }
        let shared = self.shared_slot.load(Ordering::Acquire);
        if self.target.direct_reads_safe() {
            let Some(ev) = self.slot().get() else {
                return CounterPollState::Pending;
            };
            if !shared && ev.invalid() {
                return CounterPollState::Invalid;
            }
            return ev
                .poll_result()
                .map_or(CounterPollState::Pending, CounterPollState::Ready);
        }
        if !shared && self.invalid() {
            return CounterPollState::Invalid;
        }
        self.poll_result()
            .map_or(CounterPollState::Pending, CounterPollState::Ready)
    }

    fn share_pending(&self) -> Option<Arc<dyn CounterEvent>> {
        if self.invalid.load(Ordering::Acquire) {
            return None;
        }
        // Isolate invalidation on both `self` and the new sibling so neither can
        // poison the shared inner counter event.
        self.shared_slot.store(true, Ordering::Release);
        let shared_slot = Arc::clone(self.slot());
        if self.target.direct_reads_safe() && !self.target.is_closed() {
            if let Some(event_pool) = self.event_pool.as_ref() {
                if let Some(mut recycled) =
                    pop_tls_counter_event::<R>(event_pool).or_else(|| event_pool.pop())
                {
                    if let Some(ev) = Arc::get_mut(&mut recycled) {
                        if let Some(old_slot) = ev.slot.replace(shared_slot) {
                            if let Some(slot_pool) = self.slot_pool.as_ref() {
                                let _ = slot_pool.push(old_slot);
                            }
                        }
                        ev.invalid.store(false, Ordering::Relaxed);
                        ev.shared_slot.store(true, Ordering::Relaxed);
                        return Some(recycled as Arc<dyn CounterEvent>);
                    }
                    return Some(Arc::new(Self {
                        slot: Some(Arc::clone(self.slot())),
                        invalid: AtomicBool::new(false),
                        shared_slot: AtomicBool::new(true),
                        target: self.target.clone(),
                        slot_pool: self.slot_pool.clone(),
                        event_pool: self.event_pool.clone(),
                    }));
                }
            }
        }
        Some(Arc::new(Self {
            slot: Some(shared_slot),
            invalid: AtomicBool::new(false),
            shared_slot: AtomicBool::new(true),
            target: self.target.clone(),
            slot_pool: self.slot_pool.clone(),
            event_pool: self.event_pool.clone(),
        }))
    }

    fn as_any(&self) -> Option<&dyn std::any::Any> {
        Some(self)
    }

    fn recycle(mut self: Arc<Self>) {
        if !self.target.direct_reads_safe() || self.target.is_closed() {
            return;
        }
        // Extract pool address without cloning `Arc` on the hot TLS path.
        let pool_addr = Arc::get_mut(&mut self).and_then(|ev| {
            let pool_addr = ev.event_pool.as_ref().map(|p| Arc::as_ptr(p).addr())?;
            if let Some(cell) = ev.slot.as_mut().and_then(Arc::get_mut) {
                let _ = cell.take();
            } else {
                let spare = ev.slot_pool.as_ref().and_then(|p| p.pop())?;
                ev.slot = Some(spare);
            }
            ev.invalid.store(false, Ordering::Relaxed);
            ev.shared_slot.store(false, Ordering::Relaxed);
            Some(pool_addr)
        });
        if let Some(pool_addr) = pool_addr {
            if let Err(ev) = push_tls_counter_event(pool_addr, self) {
                // Cold TLS-overflow branch: clone the pool `Arc` only here.
                if let Some(pool) = ev.event_pool.as_ref().map(Arc::clone) {
                    let _ = pool.push(ev);
                }
            }
        }
    }
}

/// A render-thread-backed image-array proxy.
pub struct ThreadedImageArray<R: BackendRenderer + 'static> {
    inner: Option<Arc<R::ImageArray>>,
    target: DispatchTarget<R>,
    /// Bumped on every content mutation so the GAL producer shadow never drops
    /// a rebind of the same `Arc` after in-place slot updates.
    mutation_seq: std::sync::atomic::AtomicU64,
}

impl<R: BackendRenderer + 'static> ThreadedImageArray<R> {
    /// Wrap a backend image array + the render thread.
    #[must_use]
    pub const fn new(inner: Arc<R::ImageArray>, thread: Arc<RenderThread<R>>) -> Self {
        Self {
            inner: Some(inner),
            target: DispatchTarget::Thread(thread),
            mutation_seq: std::sync::atomic::AtomicU64::new(0),
        }
    }

    /// Wrap a backend image array sharing the renderer's batched command stream.
    #[must_use]
    pub(crate) const fn with_stream(
        inner: Arc<R::ImageArray>,
        stream: Arc<BatchStream<R>>,
    ) -> Self {
        Self {
            inner: Some(inner),
            target: DispatchTarget::Stream(stream),
            mutation_seq: std::sync::atomic::AtomicU64::new(0),
        }
    }

    /// Current content mutation sequence number for shadow de-duplication.
    #[inline]
    #[must_use]
    pub(crate) fn mutation_seq(&self) -> u64 {
        self.mutation_seq.load(std::sync::atomic::Ordering::Relaxed)
    }

    /// The underlying backend image array.
    ///
    /// # Panics
    ///
    /// Never panics before `Drop` runs.
    #[must_use]
    pub const fn inner(&self) -> &Arc<R::ImageArray> {
        self.inner
            .as_ref()
            .expect("ThreadedImageArray used after drop")
    }
}

impl<R: BackendRenderer + 'static> Drop for ThreadedImageArray<R> {
    fn drop(&mut self) {
        if let Some(inner) = self.inner.take() {
            match &self.target {
                DispatchTarget::Stream(s) => s.push(RenderCmd::DropImageArray(inner)),
                DispatchTarget::Thread(t) => t.run(move |_| drop(inner)),
            }
        }
    }
}

impl<R: BackendRenderer + 'static> ImageArray for ThreadedImageArray<R> {
    type Texture = ThreadedTexture<R>;

    fn set_images(&self, index: i32, images: &[&Self::Texture]) {
        self.mutation_seq
            .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let array = Arc::clone(self.inner());
        let textures = images.iter().map(|t| t.inner());
        match &self.target {
            DispatchTarget::Stream(s) => s.with_batch(|batch| {
                let images = batch.push_textures(textures);
                batch.cmds.push(RenderCmd::ImageArraySetImages {
                    array,
                    index,
                    images,
                });
            }),
            DispatchTarget::Thread(t) => {
                let owned: Vec<Arc<R::Texture>> = textures.map(Arc::clone).collect();
                t.run(move |_| {
                    let refs: Vec<&R::Texture> = owned.iter().map(AsRef::as_ref).collect();
                    array.set_images(index, &refs);
                });
            }
        }
    }

    fn clear_images(&self, indices: &[i32]) {
        if indices.is_empty() {
            return;
        }
        self.mutation_seq
            .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let array = Arc::clone(self.inner());
        let indices: Box<[i32]> = indices.into();
        match &self.target {
            DispatchTarget::Stream(s) => {
                s.push(RenderCmd::ImageArrayClearImages { array, indices });
            }
            DispatchTarget::Thread(t) => t.run(move |_| array.clear_images(&indices)),
        }
    }
}

/// A render-thread-backed texture+sampler-array proxy.
pub struct ThreadedTextureArray<R: BackendRenderer + 'static> {
    inner: Option<Arc<R::TextureArray>>,
    target: DispatchTarget<R>,
    /// Bumped on every content mutation so the GAL producer shadow never drops
    /// a rebind of the same `Arc` after in-place slot updates.
    mutation_seq: std::sync::atomic::AtomicU64,
}

impl<R: BackendRenderer + 'static> ThreadedTextureArray<R> {
    /// Wrap a backend texture array + the render thread.
    #[must_use]
    pub const fn new(inner: Arc<R::TextureArray>, thread: Arc<RenderThread<R>>) -> Self {
        Self {
            inner: Some(inner),
            target: DispatchTarget::Thread(thread),
            mutation_seq: std::sync::atomic::AtomicU64::new(0),
        }
    }

    /// Wrap a backend texture array sharing the renderer's batched command stream.
    #[must_use]
    pub(crate) const fn with_stream(
        inner: Arc<R::TextureArray>,
        stream: Arc<BatchStream<R>>,
    ) -> Self {
        Self {
            inner: Some(inner),
            target: DispatchTarget::Stream(stream),
            mutation_seq: std::sync::atomic::AtomicU64::new(0),
        }
    }

    /// Current content mutation sequence number for shadow de-duplication.
    #[inline]
    #[must_use]
    pub(crate) fn mutation_seq(&self) -> u64 {
        self.mutation_seq.load(std::sync::atomic::Ordering::Relaxed)
    }

    /// The underlying backend texture array.
    ///
    /// # Panics
    ///
    /// Never panics before `Drop` runs.
    #[must_use]
    pub const fn inner(&self) -> &Arc<R::TextureArray> {
        self.inner
            .as_ref()
            .expect("ThreadedTextureArray used after drop")
    }
}

impl<R: BackendRenderer + 'static> Drop for ThreadedTextureArray<R> {
    fn drop(&mut self) {
        if let Some(inner) = self.inner.take() {
            match &self.target {
                DispatchTarget::Stream(s) => s.push(RenderCmd::DropTextureArray(inner)),
                DispatchTarget::Thread(t) => t.run(move |_| drop(inner)),
            }
        }
    }
}

impl<R: BackendRenderer + 'static> TextureArray for ThreadedTextureArray<R> {
    type Texture = ThreadedTexture<R>;
    type Sampler = ThreadedSampler<R>;

    fn set_samplers(&self, index: i32, samplers: &[&Self::Sampler]) {
        self.mutation_seq
            .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let array = Arc::clone(self.inner());
        let samplers = samplers.iter().map(|s| s.inner());
        match &self.target {
            DispatchTarget::Stream(s) => s.with_batch(|batch| {
                let samplers = batch.push_samplers(samplers);
                batch.cmds.push(RenderCmd::TextureArraySetSamplers {
                    array,
                    index,
                    samplers,
                });
            }),
            DispatchTarget::Thread(t) => {
                let owned: Vec<Arc<R::Sampler>> = samplers.map(Arc::clone).collect();
                t.run(move |_| {
                    let refs: Vec<&R::Sampler> = owned.iter().map(AsRef::as_ref).collect();
                    array.set_samplers(index, &refs);
                });
            }
        }
    }

    fn set_textures(&self, index: i32, textures: &[&Self::Texture]) {
        self.mutation_seq
            .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let array = Arc::clone(self.inner());
        let textures = textures.iter().map(|t| t.inner());
        match &self.target {
            DispatchTarget::Stream(s) => s.with_batch(|batch| {
                let textures = batch.push_textures(textures);
                batch.cmds.push(RenderCmd::TextureArraySetTextures {
                    array,
                    index,
                    textures,
                });
            }),
            DispatchTarget::Thread(t) => {
                let owned: Vec<Arc<R::Texture>> = textures.map(Arc::clone).collect();
                t.run(move |_| {
                    let refs: Vec<&R::Texture> = owned.iter().map(AsRef::as_ref).collect();
                    array.set_textures(index, &refs);
                });
            }
        }
    }

    fn set_samplers_sparse(&self, updates: &[(i32, &Self::Sampler)]) {
        if updates.is_empty() {
            return;
        }
        self.mutation_seq
            .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let array = Arc::clone(self.inner());
        let updates = updates.iter().map(|&(idx, s)| (idx, s.inner()));
        match &self.target {
            DispatchTarget::Stream(s) => s.with_batch(|batch| {
                let updates = batch.push_sparse_samplers(updates);
                batch
                    .cmds
                    .push(RenderCmd::TextureArraySetSamplersSparse { array, updates });
            }),
            DispatchTarget::Thread(t) => {
                let owned: Vec<(i32, Arc<R::Sampler>)> =
                    updates.map(|(idx, s)| (idx, Arc::clone(s))).collect();
                t.run(move |_| {
                    let refs: Vec<(i32, &R::Sampler)> =
                        owned.iter().map(|(idx, s)| (*idx, s.as_ref())).collect();
                    array.set_samplers_sparse(&refs);
                });
            }
        }
    }

    fn set_textures_sparse(&self, updates: &[(i32, &Self::Texture)]) {
        if updates.is_empty() {
            return;
        }
        self.mutation_seq
            .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let array = Arc::clone(self.inner());
        let updates = updates.iter().map(|&(idx, t)| (idx, t.inner()));
        match &self.target {
            DispatchTarget::Stream(s) => s.with_batch(|batch| {
                let updates = batch.push_sparse_textures(updates);
                batch
                    .cmds
                    .push(RenderCmd::TextureArraySetTexturesSparse { array, updates });
            }),
            DispatchTarget::Thread(t) => {
                let owned: Vec<(i32, Arc<R::Texture>)> =
                    updates.map(|(idx, t)| (idx, Arc::clone(t))).collect();
                t.run(move |_| {
                    let refs: Vec<(i32, &R::Texture)> =
                        owned.iter().map(|(idx, t)| (*idx, t.as_ref())).collect();
                    array.set_textures_sparse(&refs);
                });
            }
        }
    }

    fn clear_textures(&self, indices: &[i32]) {
        if indices.is_empty() {
            return;
        }
        self.mutation_seq
            .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let array = Arc::clone(self.inner());
        let indices: Box<[i32]> = indices.into();
        match &self.target {
            DispatchTarget::Stream(s) => {
                s.push(RenderCmd::TextureArrayClearTextures { array, indices });
            }
            DispatchTarget::Thread(t) => t.run(move |_| array.clear_textures(&indices)),
        }
    }
}

#[cfg(test)]
#[allow(clippy::wildcard_imports)]
mod tests {
    use super::*;
    use crate::traits::{Pipeline, Window};
    use crate::*;
    use std::sync::Mutex;
    use std::sync::atomic::AtomicUsize;
    use std::thread::ThreadId;

    struct DropTracker {
        log: Arc<Mutex<Vec<(&'static str, ThreadId)>>>,
        kind: &'static str,
    }

    impl Drop for DropTracker {
        fn drop(&mut self) {
            self.log
                .lock()
                .expect("drop log")
                .push((self.kind, std::thread::current().id()));
        }
    }

    impl Texture for DropTracker {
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
            Self {
                log: Arc::clone(&self.log),
                kind: "texture_view",
            }
        }
        fn set_storage(&self, _: BufferRange) {}
        fn release(&self) {}
    }

    impl Sampler for DropTracker {}

    impl Program for DropTracker {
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

    impl CounterEvent for DropTracker {
        fn supports_host_conditional_rendering(&self) -> bool {
            true
        }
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

    impl DropTracker {
        /// Logs `kind` once for every one of `indices`.
        fn log_indices(&self, kind: &'static str, indices: &[i32]) {
            let entry = (kind, std::thread::current().id());
            let entries = indices.iter().map(|_| entry);
            self.log.lock().expect("drop log").extend(entries);
        }
    }

    impl ImageArray for DropTracker {
        type Texture = Self;
        fn set_images(&self, _: i32, _: &[&Self::Texture]) {}
        fn clear_images(&self, indices: &[i32]) {
            self.log_indices("clear_images", indices);
        }
    }

    impl TextureArray for DropTracker {
        type Texture = Self;
        type Sampler = Self;
        fn set_samplers(&self, _: i32, _: &[&Self::Sampler]) {}
        fn set_textures(&self, _: i32, _: &[&Self::Texture]) {}
        fn clear_textures(&self, indices: &[i32]) {
            self.log_indices("clear_textures", indices);
        }
    }

    struct DummyWindow;
    impl Window for DummyWindow {
        type Texture = DropTracker;
        fn present(&self, _: &Self::Texture, _: ImageCrop, _: Box<dyn FnOnce() + Send>) {}
        fn set_size(&self, _: i32, _: i32) {}
        fn change_vsync_mode(&self, _: VSyncMode) {}
        fn set_anti_aliasing(&self, _: AntiAliasing) {}
        fn set_scaling_filter(&self, _: ScalingFilter) {}
        fn set_scaling_filter_level(&self, _: f32) {}
        fn set_color_space_passthrough(&self, _: bool) {}
    }

    #[derive(Default)]
    struct DummyPipeline {
        /// Host conditional rendering predicates begun so far.
        predicates: Arc<AtomicUsize>,
    }
    impl Pipeline for DummyPipeline {
        type Texture = DropTracker;
        type Sampler = DropTracker;
        type Program = DropTracker;
        type CounterEvent = DropTracker;
        type ImageArray = DropTracker;
        type TextureArray = DropTracker;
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
        fn draw(&self, _: i32, _: i32, _: i32, _: i32) {}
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
            self.predicates.fetch_add(1, Ordering::AcqRel);
        }
        fn begin_host_conditional_rendering_value(&self, _: &Self::CounterEvent, _: u64, _: bool) {
            self.predicates.fetch_add(1, Ordering::AcqRel);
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

    struct TrackingRenderer {
        log: Arc<Mutex<Vec<(&'static str, ThreadId)>>>,
        pipeline: DummyPipeline,
        window: DummyWindow,
    }

    impl BackendRenderer for TrackingRenderer {
        type Texture = DropTracker;
        type Sampler = DropTracker;
        type Program = DropTracker;
        type CounterEvent = DropTracker;
        type ImageArray = DropTracker;
        type TextureArray = DropTracker;
        type Window = DummyWindow;
        type Pipeline = DummyPipeline;
        type InterruptAction = dyn Fn(Box<dyn FnOnce() + Send>) + Send + Sync;

        fn pipeline(&self) -> &Self::Pipeline {
            &self.pipeline
        }
        fn window(&self) -> &Self::Window {
            &self.window
        }
        fn create_texture(&self, _: TextureCreateInfo) -> Self::Texture {
            DropTracker {
                log: Arc::clone(&self.log),
                kind: "texture",
            }
        }
        fn create_sampler(&self, _: SamplerCreateInfo) -> Self::Sampler {
            DropTracker {
                log: Arc::clone(&self.log),
                kind: "sampler",
            }
        }
        fn create_program(&self, _: &[ShaderSource], _: ShaderInfo) -> Self::Program {
            DropTracker {
                log: Arc::clone(&self.log),
                kind: "program",
            }
        }
        fn create_image_array(&self, _: i32, _: bool) -> Self::ImageArray {
            DropTracker {
                log: Arc::clone(&self.log),
                kind: "image_array",
            }
        }
        fn create_texture_array(&self, _: i32, _: bool) -> Self::TextureArray {
            DropTracker {
                log: Arc::clone(&self.log),
                kind: "texture_array",
            }
        }
        fn report_counter(&self, _: CounterType, _: f32, _: bool) -> Self::CounterEvent {
            DropTracker {
                log: Arc::clone(&self.log),
                kind: "counter",
            }
        }
        fn load_program_binary(&self, _: &[u8], _: bool, _: ShaderInfo) -> Self::Program {
            DropTracker {
                log: Arc::clone(&self.log),
                kind: "program",
            }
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
    }

    #[test]
    fn conditional_rendering_on_a_known_counter_does_not_wait_for_the_render_thread() {
        let predicates = Arc::new(AtomicUsize::new(0));
        let seen = Arc::clone(&predicates);
        let renderer = crate::multithreading::ThreadedRenderer::new(move || TrackingRenderer {
            log: Arc::new(Mutex::new(Vec::new())),
            pipeline: DummyPipeline { predicates },
            window: DummyWindow,
        });
        let counter = renderer.report_counter(CounterType::SamplesPassed, 1.0, false);
        // A synchronous call runs everything queued, including the counter report.
        let _ = renderer.program_count();

        let (release, blocked) = std::sync::mpsc::channel::<()>();
        renderer.thread().run(move |_| {
            let _ = blocked.recv();
        });
        // Either call would deadlock here if it waited for the render thread.
        let pipeline = renderer.pipeline();
        assert!(pipeline.try_host_conditional_rendering_value(&counter, 0, false));
        assert!(pipeline.try_host_conditional_rendering_event(&counter, &counter, true));
        assert_eq!(seen.load(Ordering::Acquire), 0);

        // The same goes for a counter the render thread has not created yet.
        let pending = renderer.report_counter(CounterType::SamplesPassed, 1.0, false);
        assert!(pending.slot().get().is_none());
        assert!(pipeline.try_host_conditional_rendering_value(&pending, 0, false));
        assert!(pipeline.try_host_conditional_rendering_event(&counter, &pending, true));
        assert_eq!(seen.load(Ordering::Acquire), 0);

        release.send(()).expect("render thread waiting");
        let _ = renderer.program_count();
        assert_eq!(seen.load(Ordering::Acquire), 4, "all predicates executed");
    }

    #[test]
    fn conditional_rendering_falls_back_to_the_cpu_until_support_is_known() {
        let predicates = Arc::new(AtomicUsize::new(0));
        let seen = Arc::clone(&predicates);
        let renderer = crate::multithreading::ThreadedRenderer::new(move || TrackingRenderer {
            log: Arc::new(Mutex::new(Vec::new())),
            pipeline: DummyPipeline { predicates },
            window: DummyWindow,
        });
        let (release, blocked) = std::sync::mpsc::channel::<()>();
        renderer.thread().run(move |_| {
            let _ = blocked.recv();
        });
        let first = renderer.report_counter(CounterType::SamplesPassed, 1.0, false);
        let pipeline = renderer.pipeline();
        assert!(!pipeline.try_host_conditional_rendering_value(&first, 0, false));

        release.send(()).expect("render thread waiting");
        let _ = renderer.program_count();
        assert!(pipeline.try_host_conditional_rendering_value(&first, 0, false));
        let _ = renderer.program_count();
        assert_eq!(seen.load(Ordering::Acquire), 1);
    }

    #[test]
    fn all_threaded_proxies_drop_backend_resources_on_render_thread() {
        let log = Arc::new(Mutex::new(Vec::new()));
        let log_for_rt = Arc::clone(&log);
        let rt = Arc::new(RenderThread::new(move || TrackingRenderer {
            log: log_for_rt,
            pipeline: DummyPipeline::default(),
            window: DummyWindow,
        }));
        let render_tid = rt.invoke(|_| std::thread::current().id());
        let caller_tid = std::thread::current().id();
        assert_ne!(render_tid, caller_tid);

        {
            let tex = ThreadedTexture::new(
                Arc::new(DropTracker {
                    log: Arc::clone(&log),
                    kind: "texture",
                }),
                Arc::clone(&rt),
                1,
                1,
            );
            let smp = ThreadedSampler::new(
                Arc::new(DropTracker {
                    log: Arc::clone(&log),
                    kind: "sampler",
                }),
                Arc::clone(&rt),
            );
            let prg = ThreadedProgram::new(
                Arc::new(DropTracker {
                    log: Arc::clone(&log),
                    kind: "program",
                }),
                Arc::clone(&rt),
            );
            let cnt = ThreadedCounterEvent::new(
                DropTracker {
                    log: Arc::clone(&log),
                    kind: "counter",
                },
                Arc::clone(&rt),
            );
            let img = ThreadedImageArray::new(
                Arc::new(DropTracker {
                    log: Arc::clone(&log),
                    kind: "image_array",
                }),
                Arc::clone(&rt),
            );
            let arr = ThreadedTextureArray::new(
                Arc::new(DropTracker {
                    log: Arc::clone(&log),
                    kind: "texture_array",
                }),
                Arc::clone(&rt),
            );
            let _ = (&tex, &smp, &prg, &cnt, &img, &arr);
        }

        rt.invoke(|_| {});
        let entries = log.lock().expect("drop log");
        assert_eq!(entries.len(), 6, "all 6 backend resources dropped");
        for &(kind, tid) in entries.iter() {
            assert_eq!(
                (kind, tid),
                (kind, render_tid),
                "backend resource must drop on the render thread, not the caller thread"
            );
        }
    }

    #[test]
    fn array_slots_are_cleared_on_the_render_thread() {
        let log = Arc::new(Mutex::new(Vec::new()));
        let rt = Arc::new(RenderThread::new({
            let log = Arc::clone(&log);
            move || TrackingRenderer {
                log,
                pipeline: DummyPipeline::default(),
                window: DummyWindow,
            }
        }));
        let stream = Arc::new(BatchStream::new(Arc::clone(&rt), false));
        let render_tid = rt.invoke(|_| std::thread::current().id());
        let tracker = |kind| {
            Arc::new(DropTracker {
                log: Arc::clone(&log),
                kind,
            })
        };
        for with_stream in [false, true] {
            let (images, textures) = if with_stream {
                (
                    ThreadedImageArray::with_stream(tracker("image_array"), Arc::clone(&stream)),
                    ThreadedTextureArray::with_stream(
                        tracker("texture_array"),
                        Arc::clone(&stream),
                    ),
                )
            } else {
                (
                    ThreadedImageArray::new(tracker("image_array"), Arc::clone(&rt)),
                    ThreadedTextureArray::new(tracker("texture_array"), Arc::clone(&rt)),
                )
            };

            // Nothing changes, so the array does not have to be bound again either.
            images.clear_images(&[]);
            textures.clear_textures(&[]);
            assert_eq!((images.mutation_seq(), textures.mutation_seq()), (0, 0));

            images.clear_images(&[3]);
            textures.clear_textures(&[1, 5]);
            assert_eq!((images.mutation_seq(), textures.mutation_seq()), (1, 1));
            drop((images, textures));
            if with_stream {
                stream.flush();
            }
            rt.invoke(|_| {});

            let entries = std::mem::take(&mut *log.lock().expect("drop log"));
            let kinds = [
                "clear_images",
                "clear_textures",
                "clear_textures",
                "image_array",
                "texture_array",
            ];
            assert_eq!(entries, kinds.map(|kind| (kind, render_tid)));
        }
        stream.shutdown();
    }

    #[test]
    fn threaded_program_ids_are_strictly_monotonic_and_nonzero() {
        let log = Arc::new(Mutex::new(Vec::new()));
        let rt = Arc::new(RenderThread::new({
            let log = Arc::clone(&log);
            move || TrackingRenderer {
                log,
                pipeline: DummyPipeline::default(),
                window: DummyWindow,
            }
        }));
        let stream = Arc::new(BatchStream::new(Arc::clone(&rt), false));
        let p1 = ThreadedProgram::new(
            Arc::new(DropTracker {
                log: Arc::clone(&log),
                kind: "program",
            }),
            Arc::clone(&rt),
        );
        let p2 = ThreadedProgram::with_stream(
            Arc::new(DropTracker {
                log: Arc::clone(&log),
                kind: "program",
            }),
            Arc::clone(&stream),
        );
        let p3 = ThreadedProgram::with_stream(
            Arc::new(DropTracker {
                log: Arc::clone(&log),
                kind: "program",
            }),
            Arc::clone(&stream),
        );
        assert_ne!(p1.id(), 0);
        assert!(p1.id() < p2.id());
        assert!(p2.id() < p3.id());
        drop((p1, p2, p3));
        stream.shutdown();
    }
}
