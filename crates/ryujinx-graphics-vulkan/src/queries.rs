// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! Vulkan hardware counter query pools with ring-buffered asynchronous readback.
//!
//! Each supported `CounterType` owns a 131,072-slot `VkQueryPool` split into
//! sixteen 8,192-slot chunks. One query per counter stays open for as long as the
//! render pass that it was started in, or until the guest reports or resets the
//! counter, so most draws record no query commands at all. `report_async()`
//! captures the recorded slot range + submission ID into an `AsyncCounterSpan`
//! that resolves lock-free once its GPU fence retires.

use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock, PoisonError};

use ash::vk;
use ryujinx_graphics_gal::CounterType;

use crate::VulkanError;
use crate::cb_pool::CommandRecorder;
use crate::device::{CounterReadyState, VulkanDevice};

/// Number of chunks dividing each counter query pool for asynchronous ring reuse.
const QUERY_NUM_CHUNKS: usize = 16;
/// Number of query slots reset per chunk (`8192` draws per reset).
const QUERY_CHUNK_SLOTS: u32 = 8192;
/// Total query slots allocated per counter type (`131,072` slots = 16 chunks).
#[allow(clippy::cast_possible_truncation)]
pub(crate) const QUERY_POOL_SLOTS: u32 = QUERY_CHUNK_SLOTS * (QUERY_NUM_CHUNKS as u32);
/// Once fewer slots than this are left in a chunk, the next one is reset as soon as no
/// render pass is open, so that reports in the middle of a pass never have to end it.
const QUERY_PRE_RESET_SLOTS: u32 = 256;

/// Bit of [`CounterType::SamplesPassed`] in masks of counters.
pub(crate) const BIT_OCC: u8 = 1;
/// Bit of [`CounterType::PrimitivesGenerated`] in masks of counters.
pub(crate) const BIT_PRIM: u8 = 2;
/// Bit of [`CounterType::TransformFeedbackPrimitivesWritten`] in masks of counters.
pub(crate) const BIT_TF: u8 = 4;

/// The counters in the order of their bits.
pub(crate) const COUNTER_TYPES: [CounterType; 3] = [
    CounterType::SamplesPassed,
    CounterType::PrimitivesGenerated,
    CounterType::TransformFeedbackPrimitivesWritten,
];

/// Position of `counter_type` in arrays with one element per counter.
#[must_use]
pub(crate) const fn counter_index(counter_type: CounterType) -> usize {
    match counter_type {
        CounterType::SamplesPassed => 0,
        CounterType::PrimitivesGenerated => 1,
        CounterType::TransformFeedbackPrimitivesWritten => 2,
    }
}

/// Bit of `counter_type` in masks of counters.
#[must_use]
pub(crate) const fn counter_bit(counter_type: CounterType) -> u8 {
    match counter_type {
        CounterType::SamplesPassed => BIT_OCC,
        CounterType::PrimitivesGenerated => BIT_PRIM,
        CounterType::TransformFeedbackPrimitivesWritten => BIT_TF,
    }
}

fn qry_diag_enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| std::env::var_os("RYUJINX_DIAG_STATS").is_some())
}

static QRY_WAIT_RESOLVE_CNT: AtomicU64 = AtomicU64::new(0);
static QRY_WAIT_RESOLVE_NS: AtomicU64 = AtomicU64::new(0);
static QRY_WAIT_WRAP_SPAN_CNT: AtomicU64 = AtomicU64::new(0);
static QRY_WAIT_WRAP_SPAN_NS: AtomicU64 = AtomicU64::new(0);
static QRY_WAIT_WRAP_OPEN_CNT: AtomicU64 = AtomicU64::new(0);
static QRY_WAIT_WRAP_OPEN_NS: AtomicU64 = AtomicU64::new(0);

/// Emit query-wait diagnostic breakdown when `RYUJINX_DIAG_STATS=1`.
#[allow(clippy::cast_precision_loss)]
pub(crate) fn dump_diag_stats() {
    if !qry_diag_enabled() {
        return;
    }
    let rc = QRY_WAIT_RESOLVE_CNT.swap(0, Ordering::Relaxed);
    let rn = QRY_WAIT_RESOLVE_NS.swap(0, Ordering::Relaxed);
    let sc = QRY_WAIT_WRAP_SPAN_CNT.swap(0, Ordering::Relaxed);
    let sn = QRY_WAIT_WRAP_SPAN_NS.swap(0, Ordering::Relaxed);
    let oc = QRY_WAIT_WRAP_OPEN_CNT.swap(0, Ordering::Relaxed);
    let on = QRY_WAIT_WRAP_OPEN_NS.swap(0, Ordering::Relaxed);
    if rc + sc + oc > 0 {
        eprintln!(
            "[diag-qry] resolve={rc}({:.1}ms) wrap_span={sc}({:.1}ms) wrap_open={oc}({:.1}ms)",
            rn as f64 / 1e6,
            sn as f64 / 1e6,
            on as f64 / 1e6,
        );
    }
}

/// Detached unread open segments blocking the next query-pool chunk reset:
/// `(pool, segments, last_draw_sub_id, reset_epoch)`.
type OpenQueryDrain = (Arc<VulkanQueryPool>, Vec<(u32, u32)>, u64, u64);

/// Query slots to reset outside a render pass: `(pool, first_slot, count)`.
pub(crate) type ChunkReset = (vk::QueryPool, u32, u32);

/// The Vulkan query type and pipeline-statistic flags that record `counter_type`.
#[must_use]
pub const fn query_type_for(
    counter_type: CounterType,
) -> (vk::QueryType, vk::QueryPipelineStatisticFlags) {
    match counter_type {
        CounterType::SamplesPassed => (
            vk::QueryType::OCCLUSION,
            vk::QueryPipelineStatisticFlags::empty(),
        ),
        CounterType::PrimitivesGenerated => (
            vk::QueryType::PIPELINE_STATISTICS,
            vk::QueryPipelineStatisticFlags::from_raw(
                vk::QueryPipelineStatisticFlags::INPUT_ASSEMBLY_PRIMITIVES.as_raw()
                    | vk::QueryPipelineStatisticFlags::GEOMETRY_SHADER_PRIMITIVES.as_raw(),
            ),
        ),
        CounterType::TransformFeedbackPrimitivesWritten => (
            vk::QueryType::TRANSFORM_FEEDBACK_STREAM_EXT,
            vk::QueryPipelineStatisticFlags::empty(),
        ),
    }
}

/// Whether `device` can record a query pool for `counter_type`.
#[must_use]
pub const fn counter_type_supported(device: &VulkanDevice, counter_type: CounterType) -> bool {
    match counter_type {
        CounterType::SamplesPassed => true,
        CounterType::PrimitivesGenerated => {
            device.transform_feedback_queries_supported() || device.pipeline_statistics_supported()
        }
        CounterType::TransformFeedbackPrimitivesWritten => {
            device.transform_feedback_queries_supported()
        }
    }
}

/// A Vulkan query pool recording one query type across a fixed number of slots.
pub struct VulkanQueryPool {
    device: Arc<VulkanDevice>,
    pool: vk::QueryPool,
    query_type: vk::QueryType,
    pipeline_statistics: vk::QueryPipelineStatisticFlags,
    /// For `TRANSFORM_FEEDBACK_STREAM_EXT`: `0` = `primitives_written`, `1` = `primitives_generated`.
    tf_result_index: usize,
    count: u32,
}

impl VulkanQueryPool {
    /// Creates a query pool of `count` slots recording `query_type`.
    ///
    /// # Errors
    ///
    /// Returns [`VulkanError`] if the pool cannot be created.
    pub fn new(
        device: Arc<VulkanDevice>,
        query_type: vk::QueryType,
        count: u32,
        pipeline_statistics: vk::QueryPipelineStatisticFlags,
    ) -> Result<Self, VulkanError> {
        Self::new_with_tf_index(device, query_type, count, pipeline_statistics, 0)
    }

    /// Creates a query pool with an explicit result element index for
    /// `TRANSFORM_FEEDBACK_STREAM_EXT` (`0` = written, `1` = generated).
    fn new_with_tf_index(
        device: Arc<VulkanDevice>,
        query_type: vk::QueryType,
        count: u32,
        pipeline_statistics: vk::QueryPipelineStatisticFlags,
        tf_result_index: usize,
    ) -> Result<Self, VulkanError> {
        let info = vk::QueryPoolCreateInfo::default()
            .query_type(query_type)
            .query_count(count)
            .pipeline_statistics(pipeline_statistics);
        // SAFETY: valid create info; pool destroyed in `Drop`.
        let pool = unsafe { device.device().create_query_pool(&info, None) }?;
        Ok(Self {
            device,
            pool,
            query_type,
            pipeline_statistics,
            tf_result_index,
            count,
        })
    }

    /// The underlying `VkQueryPool` handle.
    #[must_use]
    pub const fn handle(&self) -> vk::QueryPool {
        self.pool
    }

    /// The query type this pool records.
    #[must_use]
    pub const fn query_type(&self) -> vk::QueryType {
        self.query_type
    }

    /// The number of query slots.
    #[must_use]
    pub const fn count(&self) -> u32 {
        self.count
    }

    /// Records a reset of slots `[first, first + count)` into `cmd` (must be
    /// outside a render pass).
    pub fn cmd_reset(&self, cmd: vk::CommandBuffer, first: u32, count: u32) {
        // SAFETY: `cmd` is recording outside a render pass; range is within pool.
        unsafe {
            self.device
                .device()
                .cmd_reset_query_pool(cmd, self.pool, first, count);
        }
    }

    /// Records the start of recording for `slot` into `cmd`.
    pub fn cmd_begin(&self, cmd: vk::CommandBuffer, slot: u32, precise: bool) {
        let flags = if precise {
            vk::QueryControlFlags::PRECISE
        } else {
            vk::QueryControlFlags::empty()
        };
        // SAFETY: `cmd` is recording; `slot` is within the pool and has been reset.
        unsafe {
            self.device
                .device()
                .cmd_begin_query(cmd, self.pool, slot, flags);
        }
    }

    /// Records the end of recording for `slot` into `cmd`.
    pub fn cmd_end(&self, cmd: vk::CommandBuffer, slot: u32) {
        // SAFETY: `cmd` is recording; `slot` has an active query.
        unsafe {
            self.device.device().cmd_end_query(cmd, self.pool, slot);
        }
    }

    /// Reads the 64-bit result of `slot`, blocking until available.
    ///
    /// # Errors
    ///
    /// Returns [`VulkanError`] if the result cannot be read.
    pub fn get_result(&self, slot: u32) -> Result<u64, VulkanError> {
        let flags = vk::QueryResultFlags::TYPE_64 | vk::QueryResultFlags::WAIT;
        if self.query_type == vk::QueryType::TRANSFORM_FEEDBACK_STREAM_EXT {
            // `TRANSFORM_FEEDBACK_STREAM_EXT` returns two 64-bit values per
            // slot: `[primitives_written, primitives_generated]`.
            let mut data = [[0u64; 2]];
            // SAFETY: `slot` is within the pool; `data` has 16-byte stride.
            unsafe {
                self.device
                    .device()
                    .get_query_pool_results(self.pool, slot, &mut data, flags)
            }?;
            return Ok(data[0][self.tf_result_index.min(1)]);
        }
        if self.query_type == vk::QueryType::PIPELINE_STATISTICS
            && self.pipeline_statistics.as_raw().count_ones() == 2
        {
            // `[input_assembly_primitives, geometry_shader_primitives]`: prefer
            // GS output count when a GS emitted primitives, else IA count for VS-only draws.
            let mut data = [[0u64; 2]];
            // SAFETY: `slot` is within the pool; `data` has 16-byte stride.
            unsafe {
                self.device
                    .device()
                    .get_query_pool_results(self.pool, slot, &mut data, flags)
            }?;
            return Ok(if data[0][1] > 0 {
                data[0][1]
            } else {
                data[0][0]
            });
        }
        let mut data = [0u64];
        // SAFETY: `slot` is within the pool; `data` receives one 64-bit result.
        unsafe {
            self.device
                .device()
                .get_query_pool_results(self.pool, slot, &mut data, flags)
        }?;
        Ok(data[0])
    }

    /// Reads 64-bit results for slots `first..first + dst.len()` into `dst` with
    /// one `vkGetQueryPoolResults` call per 256 slots (zero heap allocations).
    ///
    /// Call this once the submission with the queries retired. It never waits for results,
    /// since the ones that are still missing by then might never come: `dst` gets `0` for
    /// them. Returns how many those are.
    pub(crate) fn read_range_into(&self, first: u32, dst: &mut [u64]) -> Result<u32, VulkanError> {
        if self.query_type == vk::QueryType::TRANSFORM_FEEDBACK_STREAM_EXT {
            let idx = self.tf_result_index.min(1);
            return self.read_available(first, dst, |&[written, generated, _]| {
                [written, generated][idx]
            });
        }
        if self.query_type == vk::QueryType::PIPELINE_STATISTICS
            && self.pipeline_statistics.as_raw().count_ones() == 2
        {
            return self.read_available(first, dst, |&[assembled, geometry, _]| {
                if geometry > 0 { geometry } else { assembled }
            });
        }
        self.read_available(first, dst, |&[count, _]| count)
    }

    /// [`Self::read_range_into`] for queries with results of `N` words, including the one
    /// that tells whether the others are available. `value` picks what to return of them.
    fn read_available<const N: usize>(
        &self,
        first: u32,
        dst: &mut [u64],
        value: impl Fn(&[u64; N]) -> u64,
    ) -> Result<u32, VulkanError> {
        let flags = vk::QueryResultFlags::TYPE_64 | vk::QueryResultFlags::WITH_AVAILABILITY;
        let mut results = [[0u64; N]; RESOLVE_BATCH_SLOTS];
        let mut batch_first = first;
        let mut unavailable = 0;
        for dst in dst.chunks_mut(RESOLVE_BATCH_SLOTS) {
            let results = &mut results[..dst.len()];
            // SAFETY: the slots are within the pool, and each element of `results` has room
            // for the whole result of one.
            let read = unsafe {
                self.device
                    .device()
                    .get_query_pool_results(self.pool, batch_first, results, flags)
            };
            match read {
                // The available ones among them are there even if others are not.
                Ok(()) | Err(vk::Result::NOT_READY) => {}
                Err(err) => return Err(err.into()),
            }
            for (out, result) in dst.iter_mut().zip(results.iter()) {
                let is_available = result[N - 1] != 0;
                *out = if is_available { value(result) } else { 0 };
                unavailable += u32::from(!is_available);
                batch_first += 1;
            }
        }
        if unavailable > 0 {
            tracing::warn!(
                query_type = ?self.query_type,
                first,
                count = dst.len(),
                unavailable,
                "retired counter queries without a result count as zero"
            );
        }
        Ok(unavailable)
    }

    /// Reads and sums 64-bit results for slots `first..first + count`.
    pub(crate) fn sum_range(&self, first: u32, count: u32) -> Result<u64, VulkanError> {
        let len = count as usize;
        if len == 0 {
            return Ok(0);
        }
        if len <= 32 {
            let mut stack = [0u64; 32];
            let slice = &mut stack[..len];
            self.read_range_into(first, slice)?;
            return Ok(slice.iter().copied().fold(0u64, u64::saturating_add));
        }
        let mut data = vec![0u64; len];
        self.read_range_into(first, &mut data)?;
        Ok(data.into_iter().fold(0u64, u64::saturating_add))
    }
}

impl Drop for VulkanQueryPool {
    fn drop(&mut self) {
        let _ = self.device.flush_and_wait();
        // SAFETY: device is drained; pool destroyed once.
        unsafe {
            self.device.device().destroy_query_pool(self.pool, None);
        }
    }
}

/// The counter query to bracket a single draw with.
#[derive(Clone, Copy, Default)]
pub struct DrawQuery {
    /// The query pool to record into.
    pub pool: vk::QueryPool,
    /// The slot within the pool to record this draw's query into.
    pub slot: u32,
    /// Request precise (exact sample-count) occlusion results.
    pub precise: bool,
    /// Record via `vkCmdBeginQueryIndexedEXT` (stream 0) for TF primitive counts.
    pub indexed: bool,
}

/// A query that counts every draw from its start to the end of the render pass, or until
/// its counter is reported or reset.
#[derive(Clone, Copy)]
pub(crate) struct ActiveRpQuery {
    /// The query to record.
    pub(crate) query: DrawQuery,
    /// The counter that the query belongs to.
    pub(crate) counter_type: CounterType,
}

/// A query slot that a draw is going to use.
///
/// Draws can still fail to be recorded after reserving it, and others may submit the open
/// command buffer before. So the slot only counts as used, by the submission that is open
/// then, once [`Self::begin`] started the query. Dropping this instead gives the slot back,
/// and no report ever waits for it.
pub(crate) struct ReservedQuery<'a> {
    counters: &'a Mutex<CountersInner>,
    active: ActiveRpQuery,
}

impl ReservedQuery<'_> {
    /// The counter that the query belongs to.
    pub(crate) const fn counter_type(&self) -> CounterType {
        self.active.counter_type
    }

    /// Start the query in the open render pass of `rec`. The reset of its slot must have
    /// been recorded.
    ///
    /// # Panics
    ///
    /// Panics if no render pass is open, or if the counter lock is poisoned.
    pub(crate) fn begin(self, device: &VulkanDevice, rec: &mut CommandRecorder) {
        rec.begin_rp_query(device, self.active);
        self.note_begun(rec.current_submission_id());
    }

    /// Note that the query started in the open submission `submission_id`. The recorder must
    /// still be locked since then.
    fn note_begun(self, submission_id: u64) {
        self.counters
            .lock()
            .expect("counter lock")
            .counter_mut(self.active.counter_type)
            .note_begun(self.active.query.slot, submission_id);
    }
}

impl Drop for ReservedQuery<'_> {
    fn drop(&mut self) {
        self.counters
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .counter_mut(self.active.counter_type)
            .release_slot(self.active.query.slot);
    }
}

/// Queries to start in a render pass, and the resets that have to come before it.
#[derive(Default)]
pub(crate) struct RpQueryBatch<'a> {
    /// Up to two chunks per counter: the one its query is in, and the next one.
    resets: [ChunkReset; 6],
    reset_len: usize,
    queries: [Option<ReservedQuery<'a>>; 3],
}

impl<'a> RpQueryBatch<'a> {
    /// Query slots to reset outside a render pass before starting any of the queries.
    #[must_use]
    pub(crate) fn resets(&self) -> &[ChunkReset] {
        &self.resets[..self.reset_len]
    }

    /// Take the queries to start inside the render pass.
    pub(crate) fn take_queries(&mut self) -> impl Iterator<Item = ReservedQuery<'a>> {
        self.queries.iter_mut().filter_map(Option::take)
    }

    /// The counters that have a query in here.
    #[must_use]
    pub(crate) fn mask(&self) -> u8 {
        self.queries
            .iter()
            .flatten()
            .fold(0, |mask, query| mask | counter_bit(query.counter_type()))
    }

    const fn push_reset(&mut self, reset: ChunkReset) {
        self.resets[self.reset_len] = reset;
        self.reset_len += 1;
    }
}

/// Adds `count` scaled by `divisor` into `accumulated` (`ceil(count / divisor)`).
fn accumulate(accumulated: u64, count: u64, divisor: f64) -> u64 {
    let count_f: f64 = num_traits::cast(count).unwrap_or(f64::INFINITY);
    let scaled = (count_f / divisor).ceil();
    let add: u64 = num_traits::cast(scaled).unwrap_or(count);
    accumulated.saturating_add(add)
}

/// Iteratively drops a chain of [`AsyncCounterSpan`] predecessors in `O(1)`
/// stack space so un-reset counter histories spanning hundreds of thousands of
/// reports can never overflow the render thread's stack.
fn drop_span_chain(mut next: Option<Arc<AsyncCounterSpan>>) {
    while let Some(arc) = next {
        match Arc::try_unwrap(arc) {
            Ok(mut span) => {
                next = span.prev.get_mut().take();
                // `span` drops here with `prev == None` (`O(1)` stack).
            }
            Err(_) => break,
        }
    }
}

/// Maximum number of contiguous query slots batch-read in one
/// `vkGetQueryPoolResults` call inside `RegularCounter::try_resolve_pending`.
const RESOLVE_BATCH_SLOTS: usize = 256;

/// Maximum resolved `Arc<AsyncCounterSpan>` allocations retained per counter
/// for zero-malloc in-place recycling across consecutive `report_async` calls.
const MAX_RECYCLABLE_SPANS: usize = 4096;

/// Shared already-resolved zero-value span returned by
/// `AsyncCounterSpan::resolved_immediate(0)` without per-call heap allocation.
static RESOLVED_ZERO_SPAN: OnceLock<Arc<AsyncCounterSpan>> = OnceLock::new();

/// Inline storage for [`AsyncCounterSpan`] query segments, avoiding heap `Vec`
/// allocations on the overwhelming 0- and 1-segment reporting paths.
#[derive(Debug)]
enum SpanSegments {
    Empty,
    Single((u32, u32)),
    Multi(Box<[(u32, u32)]>),
}

impl SpanSegments {
    #[inline]
    const fn is_empty(&self) -> bool {
        matches!(self, Self::Empty)
    }

    #[inline]
    const fn len(&self) -> usize {
        match self {
            Self::Empty => 0,
            Self::Single(_) => 1,
            Self::Multi(s) => s.len(),
        }
    }

    #[inline]
    fn as_slice(&self) -> &[(u32, u32)] {
        match self {
            Self::Empty => &[],
            Self::Single(seg) => std::slice::from_ref(seg),
            Self::Multi(s) => s,
        }
    }

    #[inline]
    const fn single(&self) -> Option<(u32, u32)> {
        match *self {
            Self::Single(seg) => Some(seg),
            Self::Empty | Self::Multi(_) => None,
        }
    }

    fn from_open(open: &mut Vec<(u32, u32)>, tail: Option<(u32, u32)>) -> Self {
        if open.is_empty() {
            return tail.map_or(Self::Empty, Self::Single);
        }
        if let Some(seg) = tail {
            open.push(seg);
        }
        if open.len() == 1 {
            let seg = open.pop().expect("len == 1");
            return Self::Single(seg);
        }
        let boxed: Box<[(u32, u32)]> = open.as_slice().into();
        open.clear();
        Self::Multi(boxed)
    }
}

/// Asynchronous GPU counter query span resolved lock-free once its owning
/// submission fence retires.
pub(crate) struct AsyncCounterSpan {
    pool: Option<Arc<VulkanQueryPool>>,
    base_raw: u64,
    segments: SpanSegments,
    submission_id: u64,
    /// Highest GPU submission ID needed across this span and all of its
    /// unresolved predecessors (`0` when no GPU query segment is pending),
    /// allowing `try_resolve()` to reject in-flight chains in O(1) without
    /// walking `prev` or allocating a `Vec`.
    max_submission_id: u64,
    /// Predecessor in an un-reset accumulation chain; detached as soon as this
    /// span resolves so resolved histories are reclaimed immediately instead of
    /// retaining an unbounded `Arc` linked list for the entire session.
    prev: parking_lot::Mutex<Option<Arc<Self>>>,
    divisor: f64,
    resolved: AtomicBool,
    value: AtomicU64,
    /// Optional pre-reduced `u32` predicate slot index (`>= QUERY_POOL_SLOTS + 1`)
    /// inside `cond_pred_buf` populated during prepass end so multi-draw occlusion
    /// conditional rendering binds with zero render-pass breaks.
    reduced_pred_slot: AtomicU32,
    resolve_lock: parking_lot::Mutex<()>,
}

impl Drop for AsyncCounterSpan {
    fn drop(&mut self) {
        let prev = self.prev.get_mut().take();
        drop_span_chain(prev);
    }
}

impl AsyncCounterSpan {
    /// Creates an already-resolved span carrying `value` with zero Vulkan work.
    #[must_use]
    pub(crate) fn resolved_immediate(value: u64) -> Arc<Self> {
        if value == 0 {
            return Arc::clone(RESOLVED_ZERO_SPAN.get_or_init(|| {
                Arc::new(Self {
                    pool: None,
                    base_raw: 0,
                    segments: SpanSegments::Empty,
                    submission_id: 0,
                    max_submission_id: 0,
                    prev: parking_lot::Mutex::new(None),
                    divisor: 1.0,
                    resolved: AtomicBool::new(true),
                    value: AtomicU64::new(0),
                    reduced_pred_slot: AtomicU32::new(0),
                    resolve_lock: parking_lot::Mutex::new(()),
                })
            }));
        }
        Arc::new(Self {
            pool: None,
            base_raw: 0,
            segments: SpanSegments::Empty,
            submission_id: 0,
            max_submission_id: 0,
            prev: parking_lot::Mutex::new(None),
            divisor: 1.0,
            resolved: AtomicBool::new(true),
            value: AtomicU64::new(value),
            reduced_pred_slot: AtomicU32::new(0),
            resolve_lock: parking_lot::Mutex::new(()),
        })
    }

    #[inline]
    fn device(&self) -> Option<&VulkanDevice> {
        self.pool.as_deref().map(|p| p.device.as_ref())
    }

    #[inline]
    fn prev_arc(&self) -> Option<Arc<Self>> {
        self.prev.lock().clone()
    }

    #[inline]
    fn prev_is_ptr_eq(&self, other: &Arc<Self>) -> bool {
        self.prev
            .lock()
            .as_ref()
            .is_some_and(|p| Arc::ptr_eq(p, other))
    }

    /// Pre-reduced predicate slot inside `cond_pred_buf` (`0` if none yet).
    #[inline]
    #[must_use]
    pub(crate) fn reduced_pred_slot(&self) -> u32 {
        self.reduced_pred_slot.load(Ordering::Acquire)
    }

    /// Record the pre-reduced predicate slot index inside `cond_pred_buf`.
    #[inline]
    pub(crate) fn set_reduced_pred_slot(&self, slot: u32) {
        self.reduced_pred_slot.store(slot, Ordering::Release);
    }

    /// Returns this span's own multi-slot occlusion segments (`total >= 2`,
    /// `<= 4` segments, `<= 256` total slots) eligible for pre-reduction at
    /// render-pass end (independent of `prev`, because conditional rendering
    /// diffs `b` against `a = b.prev`).
    #[must_use]
    pub(crate) fn own_multi_occlusion_segments(&self) -> Option<(vk::QueryPool, Vec<(u32, u32)>)> {
        if self.resolved.load(Ordering::Acquire)
            || self.base_raw != 0
            || self.segments.is_empty()
            || self.segments.len() > 4
        {
            return None;
        }
        let pool = self.pool.as_ref()?;
        if pool.query_type != vk::QueryType::OCCLUSION {
            return None;
        }
        let mut total = 0u32;
        for &(first, count) in self.segments.as_slice() {
            if count == 0 || first.saturating_add(count) > QUERY_POOL_SLOTS {
                return None;
            }
            total = total.saturating_add(count);
        }
        if !(2..=256).contains(&total) {
            return None;
        }
        Some((pool.handle(), self.segments.as_slice().to_vec()))
    }

    /// Returns a pre-reduced predicate slot index when `a` and `b` are adjacent
    /// spans in the same occlusion chain and the delta span was already reduced
    /// on GPU at prepass close (zero render-pass breaks).
    #[must_use]
    pub(crate) fn diff_pre_reduced_slot(a: &Arc<Self>, b: &Arc<Self>) -> Option<u32> {
        let delta = if b.prev_is_ptr_eq(a) {
            b
        } else if a.prev_is_ptr_eq(b) {
            a
        } else {
            return None;
        };
        if delta.resolved.load(Ordering::Acquire) || delta.base_raw != 0 {
            return None;
        }
        let slot = delta.reduced_pred_slot();
        (slot > QUERY_POOL_SLOTS).then_some(slot)
    }

    /// Returns the single-hop delta span when `a` and `b` are adjacent spans
    /// (`b.prev == a` or `a.prev == b`) with `base_raw == 0`.
    #[must_use]
    pub(crate) fn single_hop_delta<'a>(
        a: &'a Arc<Self>,
        b: &'a Arc<Self>,
    ) -> Option<&'a Arc<Self>> {
        let delta = if b.prev_is_ptr_eq(a) {
            b
        } else if a.prev_is_ptr_eq(b) {
            a
        } else {
            return None;
        };
        if delta.resolved.load(Ordering::Acquire) || delta.base_raw != 0 {
            return None;
        }
        Some(delta)
    }

    /// Whether this span has already read and cached its final result.
    #[must_use]
    pub(crate) fn is_resolved(&self) -> bool {
        self.resolved.load(Ordering::Acquire)
    }

    /// Lock-free read of the already-resolved counter value (`None` if not yet
    /// resolved by `VulkanCounters::update_counters` or `flush_and_resolve`).
    #[inline]
    #[must_use]
    pub(crate) fn resolved_value(&self) -> Option<u64> {
        self.resolved
            .load(Ordering::Acquire)
            .then(|| self.value.load(Ordering::Relaxed))
    }

    /// Whether any segment in this span overlaps `[chunk_start, chunk_end)`.
    #[must_use]
    fn touches_range(&self, chunk_start: u32, chunk_end: u32) -> bool {
        self.segments.as_slice().iter().any(|&(start, count)| {
            count > 0 && start < chunk_end && start.saturating_add(count) > chunk_start
        })
    }

    /// Lock-free check for whether GPU submission `needed` has retired,
    /// immediately returning `false` when `needed` is still in the unsubmitted
    /// open command buffer (`needed >= current_submission_id_fast()`) and
    /// otherwise polling via `reclaim_nonblocking_throttled()`.
    #[inline]
    fn submission_retired(device: &VulkanDevice, needed: u64) -> bool {
        if needed == 0 {
            return true;
        }
        if device.retired_submission_id_fast() >= needed {
            return true;
        }
        if needed >= device.current_submission_id_fast() {
            return false;
        }
        device.reclaim_nonblocking_throttled() >= needed
    }

    /// Non-blockingly resolves this single span given its already-resolved
    /// predecessor total `prev_val`.
    fn try_resolve_with_prev(&self, prev_val: u64) -> Option<u64> {
        if self.resolved.load(Ordering::Acquire) {
            return Some(self.value.load(Ordering::Relaxed));
        }
        if self.segments.is_empty() {
            let (val, old_prev, newly_resolved) = {
                let _guard = self.resolve_lock.lock();
                if self.resolved.load(Ordering::Acquire) {
                    (self.value.load(Ordering::Relaxed), None, false)
                } else {
                    let total = accumulate(prev_val, self.base_raw, self.divisor);
                    self.value.store(total, Ordering::Relaxed);
                    self.resolved.store(true, Ordering::Release);
                    (total, self.prev.lock().take(), true)
                }
            };
            drop_span_chain(old_prev);
            if let Some(device) = self.device().filter(|_| newly_resolved) {
                device.note_counter_resolved();
            }
            return Some(val);
        }
        let device = self.device()?;
        if !Self::submission_retired(device, self.submission_id) {
            return None;
        }
        Some(self.finish_readback(prev_val))
    }

    /// Flushes/waits for this single span's GPU submission and finishes
    /// readback given its already-resolved predecessor total `prev_val`.
    fn flush_and_resolve_with_prev(&self, prev_val: u64) -> u64 {
        if self.resolved.load(Ordering::Acquire) {
            return self.value.load(Ordering::Relaxed);
        }
        if !self.segments.is_empty() {
            if let Some(device) = self.device() {
                if device.retired_submission_id_fast() < self.submission_id {
                    let t0 = qry_diag_enabled().then(std::time::Instant::now);
                    let _ = device.wait_or_flush_submission_tagged(self.submission_id, 6);
                    if let Some(t0) = t0 {
                        QRY_WAIT_RESOLVE_CNT.fetch_add(1, Ordering::Relaxed);
                        QRY_WAIT_RESOLVE_NS.fetch_add(
                            u64::try_from(t0.elapsed().as_nanos()).unwrap_or(u64::MAX),
                            Ordering::Relaxed,
                        );
                    }
                }
            }
        }
        self.finish_readback(prev_val)
    }

    /// Non-blockingly resolves this span if its submission fence has retired.
    /// Returns `Some(total)` once ready, or `None` while still in flight on GPU.
    #[must_use]
    pub(crate) fn try_resolve(&self) -> Option<u64> {
        if self.resolved.load(Ordering::Acquire) {
            return Some(self.value.load(Ordering::Relaxed));
        }
        // O(1) gate before touching `prev` or allocating a `Vec`: if the newest
        // submission required by this span or any predecessor has not retired yet,
        // no part of the chain can finish resolving.
        if self.max_submission_id > 0 {
            if let Some(device) = self.device() {
                if !Self::submission_retired(device, self.max_submission_id) {
                    return None;
                }
            }
        }
        let Some(first_prev) = self.prev_arc() else {
            // Re-check `resolved` after reading `prev`: a concurrent resolver
            // sets `resolved = true` before detaching `prev`.
            if self.resolved.load(Ordering::Acquire) {
                return Some(self.value.load(Ordering::Relaxed));
            }
            return self.try_resolve_with_prev(0);
        };
        if first_prev.resolved.load(Ordering::Acquire) {
            return self.try_resolve_with_prev(first_prev.value.load(Ordering::Relaxed));
        }
        let mut chain: Vec<Arc<Self>> = Vec::new();
        let mut cur = first_prev;
        let mut base_val = 0u64;
        loop {
            if cur.resolved.load(Ordering::Acquire) {
                base_val = cur.value.load(Ordering::Relaxed);
                break;
            }
            let next = cur.prev_arc();
            if cur.resolved.load(Ordering::Acquire) {
                base_val = cur.value.load(Ordering::Relaxed);
                break;
            }
            chain.push(cur);
            match next {
                Some(n) => cur = n,
                None => break,
            }
        }
        for span in chain.into_iter().rev() {
            base_val = span.try_resolve_with_prev(base_val)?;
        }
        self.try_resolve_with_prev(base_val)
    }

    /// Flushes/waits ONLY up to this span's submission ID if still in flight,
    /// then reads and caches the final counter value.
    #[must_use]
    pub(crate) fn flush_and_resolve(&self) -> u64 {
        if self.resolved.load(Ordering::Acquire) {
            return self.value.load(Ordering::Relaxed);
        }
        let Some(first_prev) = self.prev_arc() else {
            if self.resolved.load(Ordering::Acquire) {
                return self.value.load(Ordering::Relaxed);
            }
            return self.flush_and_resolve_with_prev(0);
        };
        if first_prev.resolved.load(Ordering::Acquire) {
            return self.flush_and_resolve_with_prev(first_prev.value.load(Ordering::Relaxed));
        }
        let mut chain: Vec<Arc<Self>> = Vec::new();
        let mut cur = first_prev;
        let mut base_val = 0u64;
        loop {
            if cur.resolved.load(Ordering::Acquire) {
                base_val = cur.value.load(Ordering::Relaxed);
                break;
            }
            let next = cur.prev_arc();
            if cur.resolved.load(Ordering::Acquire) {
                base_val = cur.value.load(Ordering::Relaxed);
                break;
            }
            chain.push(cur);
            match next {
                Some(n) => cur = n,
                None => break,
            }
        }
        // Flush and wait ONCE for the newest submission in the entire chain
        // before walking predecessors, preventing GPU idle bubbles when the
        // tail span sits in the active command buffer while waiting on older
        // spans, and letting every predecessor read back lock-free.
        let mut max_sub = if self.segments.is_empty() {
            0
        } else {
            self.submission_id
        };
        let mut wait_dev = if self.segments.is_empty() {
            None
        } else {
            self.device()
        };
        for span in &chain {
            if !span.segments.is_empty() && span.submission_id > max_sub {
                max_sub = span.submission_id;
                wait_dev = span.device();
            }
        }
        if max_sub > 0 {
            if let Some(device) = wait_dev {
                if device.retired_submission_id_fast() < max_sub {
                    let t0 = qry_diag_enabled().then(std::time::Instant::now);
                    let _ = device.wait_or_flush_submission_tagged(max_sub, 6);
                    if let Some(t0) = t0 {
                        QRY_WAIT_RESOLVE_CNT.fetch_add(1, Ordering::Relaxed);
                        QRY_WAIT_RESOLVE_NS.fetch_add(
                            u64::try_from(t0.elapsed().as_nanos()).unwrap_or(u64::MAX),
                            Ordering::Relaxed,
                        );
                    }
                }
            }
        }
        for span in chain.into_iter().rev() {
            base_val = span.flush_and_resolve_with_prev(base_val);
        }
        self.flush_and_resolve_with_prev(base_val)
    }

    fn finish_with_raw_sum(&self, prev_val: u64, pool_raw_sum: u64) -> u64 {
        let (total, old_prev) = {
            let _guard = self.resolve_lock.lock();
            if self.resolved.load(Ordering::Acquire) {
                return self.value.load(Ordering::Relaxed);
            }
            let raw_sum = self.base_raw.saturating_add(pool_raw_sum);
            let total = accumulate(prev_val, raw_sum, self.divisor);
            self.value.store(total, Ordering::Relaxed);
            self.resolved.store(true, Ordering::Release);
            (total, self.prev.lock().take())
        };
        drop_span_chain(old_prev);
        total
    }

    fn finish_readback(&self, prev_val: u64) -> u64 {
        let (total, old_prev) = {
            let _guard = self.resolve_lock.lock();
            if self.resolved.load(Ordering::Acquire) {
                return self.value.load(Ordering::Relaxed);
            }
            let mut raw_sum = self.base_raw;
            if let Some(pool) = &self.pool {
                for &(first, count) in self.segments.as_slice() {
                    if let Ok(sum) = pool.sum_range(first, count) {
                        raw_sum = raw_sum.saturating_add(sum);
                    }
                }
            }
            let total = accumulate(prev_val, raw_sum, self.divisor);
            self.value.store(total, Ordering::Relaxed);
            self.resolved.store(true, Ordering::Release);
            (total, self.prev.lock().take())
        };
        drop_span_chain(old_prev);
        if let Some(device) = self.device() {
            device.note_counter_resolved();
        }
        total
    }

    /// Returns `Some((pool, slot))` when this span represents a single live
    /// single-word hardware occlusion query (no non-zero `prev` chain) suitable
    /// for direct GPU-side `vkCmdCopyQueryPoolResults` -> `VK_EXT_conditional_rendering`.
    #[must_use]
    pub(crate) fn single_occlusion_slot(&self) -> Option<(vk::QueryPool, u32)> {
        let prev = self.prev_arc();
        if self.resolved.load(Ordering::Acquire) || self.base_raw != 0 {
            return None;
        }
        let prev_zero = prev.as_ref().is_none_or(|p| p.try_resolve() == Some(0));
        let (slot, 1) = self.segments.single()? else {
            return None;
        };
        if !prev_zero {
            return None;
        }
        let pool = self.pool.as_ref()?;
        if pool.query_type != vk::QueryType::OCCLUSION {
            return None;
        }
        Some((pool.handle(), slot))
    }

    /// Returns `Some((pool, slot))` when `a` and `b` are adjacent spans in the
    /// same occlusion query chain separated by exactly one query slot, so
    /// `value(a) == value(b)` iff that single slot's sample count is `0`.
    #[must_use]
    pub(crate) fn diff_single_occlusion_slot(
        a: &Arc<Self>,
        b: &Arc<Self>,
    ) -> Option<(vk::QueryPool, u32)> {
        let delta = if b.prev_is_ptr_eq(a) {
            b
        } else if a.prev_is_ptr_eq(b) {
            a
        } else {
            return None;
        };
        if delta.resolved.load(Ordering::Acquire) || delta.base_raw != 0 {
            return None;
        }
        let (slot, 1) = delta.segments.single()? else {
            return None;
        };
        let pool = delta.pool.as_ref()?;
        if pool.query_type != vk::QueryType::OCCLUSION {
            return None;
        }
        Some((pool.handle(), slot))
    }

    /// Returns `Some((pool, segments))` (1..=4 contiguous slot ranges, <= 256
    /// total slots) when this span represents live unresolved occlusion queries
    /// with zero base/previous contribution suitable for GPU-side OR-reduction
    /// into `VK_EXT_conditional_rendering`.
    #[must_use]
    pub(crate) fn occlusion_segments(&self) -> Option<(vk::QueryPool, Vec<(u32, u32)>)> {
        let prev = self.prev_arc();
        if self.resolved.load(Ordering::Acquire) || self.base_raw != 0 || self.segments.is_empty() {
            return None;
        }
        let prev_zero = prev.as_ref().is_none_or(|p| p.try_resolve() == Some(0));
        if !prev_zero || self.segments.len() > 4 {
            return None;
        }
        let pool = self.pool.as_ref()?;
        if pool.query_type != vk::QueryType::OCCLUSION {
            return None;
        }
        let mut total = 0u32;
        for &(first, count) in self.segments.as_slice() {
            if count == 0 || first.saturating_add(count) > QUERY_POOL_SLOTS {
                return None;
            }
            total = total.saturating_add(count);
        }
        if total == 0 || total > 256 {
            return None;
        }
        Some((pool.handle(), self.segments.as_slice().to_vec()))
    }

    /// Returns `Some((pool, segments))` when `a` and `b` lie on the same live
    /// occlusion query chain within 16 `prev` hops and all delta queries between
    /// them fit in `<= 4` merged segments (`<= 256` total slots), so
    /// `value(a) == value(b)` iff the bitwise OR of those slots is `0`.
    #[must_use]
    pub(crate) fn diff_occlusion_segments(
        a: &Arc<Self>,
        b: &Arc<Self>,
    ) -> Option<(vk::QueryPool, Vec<(u32, u32)>)> {
        fn collect_between(
            hi: &Arc<AsyncCounterSpan>,
            lo: &Arc<AsyncCounterSpan>,
        ) -> Option<(vk::QueryPool, Vec<(u32, u32)>)> {
            let mut pool_handle = vk::QueryPool::null();
            let mut segs: Vec<(u32, u32)> = Vec::new();
            let mut cur = Arc::clone(hi);
            let mut found = false;
            for _ in 0..16 {
                if Arc::ptr_eq(&cur, lo) {
                    found = true;
                    break;
                }
                let next = cur.prev_arc();
                if cur.resolved.load(Ordering::Acquire) || cur.base_raw != 0 {
                    return None;
                }
                if !cur.segments.is_empty() {
                    let pool = cur.pool.as_ref()?;
                    if pool.query_type != vk::QueryType::OCCLUSION {
                        return None;
                    }
                    if pool_handle == vk::QueryPool::null() {
                        pool_handle = pool.handle();
                    } else if pool_handle != pool.handle() {
                        return None;
                    }
                    segs.extend_from_slice(cur.segments.as_slice());
                }
                cur = next?;
            }
            if !found || segs.is_empty() || pool_handle == vk::QueryPool::null() {
                return None;
            }
            segs.sort_unstable_by_key(|&(first, _)| first);
            let mut merged: Vec<(u32, u32)> = Vec::with_capacity(segs.len());
            let mut total = 0u32;
            for (first, count) in segs {
                if count == 0 || first.saturating_add(count) > QUERY_POOL_SLOTS {
                    return None;
                }
                total = total.saturating_add(count);
                if let Some((prev_first, prev_cnt)) = merged.last_mut() {
                    if prev_first.saturating_add(*prev_cnt) == first {
                        *prev_cnt = prev_cnt.saturating_add(count);
                        continue;
                    }
                }
                merged.push((first, count));
            }
            if merged.is_empty() || merged.len() > 4 || total == 0 || total > 256 {
                return None;
            }
            Some((pool_handle, merged))
        }

        collect_between(b, a).or_else(|| collect_between(a, b))
    }

    /// Returns `true` when `a` and `b` are guaranteed to evaluate to the exact
    /// same counter value without stalling the GPU (same span or zero-segment
    /// successor).
    #[must_use]
    pub(crate) fn is_same_value(a: &Arc<Self>, b: &Arc<Self>) -> bool {
        Arc::ptr_eq(a, b)
            || (b.segments.is_empty() && b.base_raw == 0 && b.prev_is_ptr_eq(a))
            || (a.segments.is_empty() && a.base_raw == 0 && a.prev_is_ptr_eq(b))
    }

    /// Compact debug string describing this span's query shape (diagnostics only).
    #[must_use]
    pub(crate) fn debug_summary(&self) -> String {
        let qtype = self.pool.as_ref().map(|p| p.query_type);
        format!(
            "qt={qtype:?} prev={} segs={:?} sub={}",
            self.prev.lock().is_some(),
            self.segments,
            self.submission_id
        )
    }
}

/// Per-[`CounterType`] hardware-counter manager handing out ring-buffered
/// query slots with zero mid-frame GPU stalls.
///
/// Counters start lazily disabled (matching C# `Counters.cs`): zero hardware
/// query commands or GPU drain stalls are issued until a title actually calls
/// `reset_counter` / `report_counter` (or records an active transform-feedback draw).
pub struct VulkanCounters {
    device: Arc<VulkanDevice>,
    /// Shared lock-free readiness atomics (`active_mask`, `min_pending_sub`,
    /// `last_reclaimed_sub`) also published to `VulkanDevice::has_ready_counters`.
    ready: Arc<CounterReadyState>,
    /// Whether some counter is about to need slots that still have to be read. Set where
    /// their results cannot be waited for; [`Self::drain_blocked_chunks`] does that.
    drain_due: AtomicBool,
    /// Whether the very next slot to allocate belongs to a chunk that still has
    /// unread slots (mandatory drain even if a render pass is currently open).
    drain_urgent: AtomicBool,
    /// Immutable occlusion `VkQueryPool` handle for lock-free shadow predicate binding.
    occlusion_pool_handle: vk::QueryPool,
    inner: Mutex<CountersInner>,
}

/// Never lock the command recorder while holding the lock of this: queries are reserved
/// with the recorder locked.
struct CountersInner {
    occlusion: RegularCounter,
    primitives: RegularCounter,
    transform_feedback: RegularCounter,
}

impl CountersInner {
    const fn counter_mut(&mut self, counter_type: CounterType) -> &mut RegularCounter {
        match counter_type {
            CounterType::SamplesPassed => &mut self.occlusion,
            CounterType::PrimitivesGenerated => &mut self.primitives,
            CounterType::TransformFeedbackPrimitivesWritten => &mut self.transform_feedback,
        }
    }
}

#[allow(clippy::struct_excessive_bools)]
struct RegularCounter {
    pool: Option<Arc<VulkanQueryPool>>,
    active: bool,
    precise: bool,
    indexed: bool,
    /// Next query slot to assign in `0..QUERY_POOL_SLOTS`. Only queries that started move
    /// this, so every slot before it has a result once its submission retires.
    write_cursor: u32,
    /// Whether a draw reserved the slot at `write_cursor`, but did not start its query yet.
    slot_reserved: bool,
    /// Start slot of the current contiguous open span (`<= write_cursor`).
    span_start: u32,
    /// Submission ID of the most recent query that started for this counter.
    last_draw_sub_id: u64,
    /// Earlier wrapped segments belonging to the current unreported span.
    open_segments: Vec<(u32, u32)>,
    /// Pre-drained raw sum from open segments flushed before their ring chunk
    /// was reset (prevents `vkCmdResetQueryPool` from wiping unread open slots
    /// when a title uses `>= QUERY_POOL_SLOTS` queries between reports).
    open_accumulated: u64,
    /// Monotonic reset counter so out-of-lock open-segment drains never apply
    /// after an intervening `reset()`.
    reset_epoch: u64,
    /// Whether each chunk has already been reset for this pass through the ring.
    chunk_ready: [bool; QUERY_NUM_CHUNKS],
    /// Outstanding async spans referencing slots in this pool.
    pending_spans: VecDeque<Arc<AsyncCounterSpan>>,
    /// Bounded freelist of resolved `Arc<AsyncCounterSpan>` allocations owned
    /// by this counter's pool for zero-malloc, zero-`Arc`-clone reuse.
    recyclable_spans: VecDeque<Arc<AsyncCounterSpan>>,
    /// Most recently reported span in the current un-reset accumulation chain.
    last_span: Option<Arc<AsyncCounterSpan>>,
    /// Whether `reset()` cleared the accumulation chain before the next report.
    clear_pending: bool,
}

impl RegularCounter {
    /// The very next slot to allocate, after the one that is reserved already.
    const fn next_slot(&self) -> u32 {
        (self.write_cursor + self.slot_reserved as u32) % QUERY_POOL_SLOTS
    }

    /// Whether the chunk holding the very next slot to allocate is not yet ready
    /// (so draining unread slots in it cannot be deferred until render-pass end).
    const fn next_slot_chunk_blocked(&self) -> bool {
        if !self.active || self.pool.is_none() {
            return false;
        }
        let next_slot = self.next_slot();
        let chunk = (next_slot / QUERY_CHUNK_SLOTS) as usize;
        !self.chunk_ready[chunk]
    }

    /// The chunk that has to be reset next, once the slots before it run low.
    fn chunk_to_reset(&self) -> Option<usize> {
        if !self.active || self.pool.is_none() {
            return None;
        }
        let next_slot = self.next_slot();
        let chunk = (next_slot / QUERY_CHUNK_SLOTS) as usize;
        if !self.chunk_ready[chunk] {
            return Some(chunk);
        }
        let left = QUERY_CHUNK_SLOTS - next_slot % QUERY_CHUNK_SLOTS;
        let following = (chunk + 1) % QUERY_NUM_CHUNKS;
        (left < QUERY_PRE_RESET_SLOTS && !self.chunk_ready[following]).then_some(following)
    }

    /// First slot of `chunk`, and the first one after it.
    #[allow(clippy::cast_possible_truncation)]
    const fn chunk_range(chunk: usize) -> (u32, u32) {
        let start = chunk as u32 * QUERY_CHUNK_SLOTS;
        (start, start + QUERY_CHUNK_SLOTS)
    }

    /// Unresolved reported spans with slots in `chunk`.
    fn spans_touching(&self, chunk: usize) -> impl Iterator<Item = &Arc<AsyncCounterSpan>> {
        let (chunk_start, chunk_end) = Self::chunk_range(chunk);
        self.pending_spans
            .iter()
            .filter(move |s| !s.is_resolved() && s.touches_range(chunk_start, chunk_end))
    }

    /// Whether the unreported span has slots in `chunk`.
    fn open_span_touches(&self, chunk: usize) -> bool {
        let (chunk_start, chunk_end) = Self::chunk_range(chunk);
        self.open_segments.iter().any(|&(start, count)| {
            count > 0 && start < chunk_end && start.saturating_add(count) > chunk_start
        }) || (self.span_start < self.write_cursor
            && self.span_start < chunk_end
            && self.write_cursor > chunk_start)
    }

    /// Whether some slots in `chunk` have to be read before it can be reset.
    fn chunk_has_unread_slots(&self, chunk: usize) -> bool {
        self.open_span_touches(chunk) || self.spans_touching(chunk).next().is_some()
    }

    /// Collect the unresolved spans that keep [`Self::chunk_to_reset`] from being reset.
    fn spans_blocking_next_chunk(&mut self) -> Vec<Arc<AsyncCounterSpan>> {
        let Some(chunk) = self.chunk_to_reset() else {
            return Vec::new();
        };
        self.prune_resolved();
        self.spans_touching(chunk).cloned().collect()
    }

    /// If the next chunk to reset overlaps any unread open slots (`open_segments`
    /// or `span_start..write_cursor`), detach those segments so the caller can
    /// flush and sum them into `open_accumulated` BEFORE `vkCmdResetQueryPool`
    /// wipes the chunk.
    fn take_open_segments_blocking_next_chunk(&mut self) -> Option<OpenQueryDrain> {
        let chunk = self.chunk_to_reset()?;
        if !self.open_span_touches(chunk) {
            return None;
        }
        let pool = Arc::clone(self.pool.as_ref()?);
        let mut segs = std::mem::take(&mut self.open_segments);
        if self.write_cursor > self.span_start {
            segs.push((self.span_start, self.write_cursor - self.span_start));
            self.span_start = self.write_cursor;
        }
        Some((pool, segs, self.last_draw_sub_id, self.reset_epoch))
    }

    /// Stash a resolved span owned by `self.pool` for in-place reuse once all
    /// external `VulkanCounterEvent` references drop.
    fn stash_recyclable(&mut self, span: Arc<AsyncCounterSpan>) {
        let Some(pool) = self.pool.as_ref() else {
            return;
        };
        if !span.pool.as_ref().is_some_and(|sp| Arc::ptr_eq(sp, pool)) {
            return;
        }
        if self.recyclable_spans.len() >= MAX_RECYCLABLE_SPANS {
            if self
                .recyclable_spans
                .front()
                .is_some_and(|s| Arc::strong_count(s) > 1)
            {
                self.recyclable_spans.pop_front();
            } else {
                return;
            }
        }
        self.recyclable_spans.push_back(span);
    }

    /// Pop an exclusively owned (`Arc::strong_count == 1`) recycled span from
    /// `self.recyclable_spans`, rotating past at most 8 still-referenced entries.
    fn take_recycled_span(&mut self) -> Option<Arc<AsyncCounterSpan>> {
        let probes = self.recyclable_spans.len().min(8);
        for _ in 0..probes {
            let mut cand = self.recyclable_spans.pop_front()?;
            if Arc::get_mut(&mut cand).is_some() {
                return Some(cand);
            }
            self.recyclable_spans.push_back(cand);
        }
        None
    }

    fn prune_resolved(&mut self) {
        while self.pending_spans.front().is_some_and(|s| s.is_resolved()) {
            if let Some(span) = self.pending_spans.pop_front() {
                self.stash_recyclable(span);
            }
        }
    }

    /// Batch-reads a contiguous run of `>= 2` single-segment retired front spans
    /// sharing `self.pool` in one `vkGetQueryPoolResults` call. Returns `true` if
    /// a batch was resolved and popped from `self.pending_spans`.
    fn try_resolve_pending_batch(
        &mut self,
        retired: u64,
        batch_buf: &mut [u64; RESOLVE_BATCH_SLOTS],
    ) -> bool {
        let Some(pool) = self.pool.as_ref() else {
            return false;
        };
        let Some(front) = self.pending_spans.front() else {
            return false;
        };
        if front.max_submission_id > retired {
            return false;
        }
        let Some((start_slot, first_cnt)) = front.segments.single() else {
            return false;
        };
        if first_cnt == 0
            || (first_cnt as usize) > batch_buf.len()
            || start_slot.saturating_add(first_cnt) > QUERY_POOL_SLOTS
            || !front.pool.as_ref().is_some_and(|p| Arc::ptr_eq(p, pool))
            || !front.prev_arc().is_none_or(|p| p.is_resolved())
        {
            return false;
        }

        let mut run_len = 1usize;
        let mut cursor = start_slot + first_cnt;
        let mut total_slots = first_cnt as usize;
        while run_len < self.pending_spans.len() {
            let s = &self.pending_spans[run_len];
            if s.is_resolved() || s.max_submission_id > retired {
                break;
            }
            let Some((seg_first, seg_cnt)) = s.segments.single() else {
                break;
            };
            if seg_first != cursor
                || seg_cnt == 0
                || total_slots + (seg_cnt as usize) > batch_buf.len()
                || cursor.saturating_add(seg_cnt) > QUERY_POOL_SLOTS
                || !s.pool.as_ref().is_some_and(|p| Arc::ptr_eq(p, pool))
            {
                break;
            }
            let prev_span = &self.pending_spans[run_len - 1];
            if !s
                .prev_arc()
                .is_none_or(|p| p.is_resolved() || Arc::ptr_eq(&p, prev_span))
            {
                break;
            }
            cursor += seg_cnt;
            total_slots += seg_cnt as usize;
            run_len += 1;
        }

        if run_len < 2
            || pool
                .read_range_into(start_slot, &mut batch_buf[..total_slots])
                .is_err()
        {
            return false;
        }

        let mut off = 0usize;
        for _ in 0..run_len {
            let span = self.pending_spans.pop_front().expect("run_len bounded");
            let (_, cnt) = span.segments.single().expect("verified single");
            let cnt_usize = cnt as usize;
            let raw_sum = batch_buf[off..off + cnt_usize]
                .iter()
                .copied()
                .fold(0u64, u64::saturating_add);
            off += cnt_usize;
            let prev_val = span.prev_arc().map_or(Some(0), |p| {
                p.is_resolved().then(|| p.value.load(Ordering::Relaxed))
            });
            if let Some(pv) = prev_val {
                let _ = span.finish_with_raw_sum(pv, raw_sum);
            } else {
                let _ = span.try_resolve();
            }
            if span.is_resolved() {
                self.stash_recyclable(span);
            }
        }
        true
    }

    /// Resolve any front pending spans whose submissions are among the `retired` ones.
    /// Contiguous single-segment spans from `self.pool` are batch-read in one
    /// `vkGetQueryPoolResults` call (up to 256 slots at a time) to slash driver
    /// call overhead on query-heavy titles.
    ///
    /// Returns `true` if at least one pending span transitioned to resolved.
    fn try_resolve_pending(&mut self, retired: u64) -> bool {
        let mut batch_buf = [0u64; RESOLVE_BATCH_SLOTS];
        let mut resolved_any = false;
        loop {
            self.prune_resolved();
            if self.try_resolve_pending_batch(retired, &mut batch_buf) {
                resolved_any = true;
                continue;
            }
            if self
                .pending_spans
                .front()
                .is_some_and(|s| s.max_submission_id <= retired && s.try_resolve().is_some())
            {
                if let Some(span) = self.pending_spans.pop_front() {
                    self.stash_recyclable(span);
                }
                resolved_any = true;
            } else {
                break;
            }
        }
        resolved_any
    }

    /// Mark `chunk` as reset and return its slots, unless some of them have to be read.
    fn reset_chunk(&mut self, chunk: usize) -> Option<ChunkReset> {
        let pool = self.pool.as_ref()?.handle();
        if self.chunk_has_unread_slots(chunk) {
            return None;
        }
        self.chunk_ready[chunk] = true;
        Some((pool, Self::chunk_range(chunk).0, QUERY_CHUNK_SLOTS))
    }

    /// Reserve one query slot, along with the reset of its chunk if that is due. Returns
    /// `None` if the counter is inactive, if another draw still has the slot, or if slots in
    /// the chunk have to be read first.
    ///
    /// Follow up with [`Self::note_begun`] or [`Self::release_slot`].
    fn take_slot(
        &mut self,
        retired: u64,
        resolved_any: &mut bool,
    ) -> Option<(Option<ChunkReset>, DrawQuery)> {
        if !self.active || self.slot_reserved {
            return None;
        }
        let pool = self.pool.as_ref()?.handle();
        if self.write_cursor >= QUERY_POOL_SLOTS {
            if self.span_start < QUERY_POOL_SLOTS {
                self.open_segments
                    .push((self.span_start, QUERY_POOL_SLOTS - self.span_start));
            }
            self.write_cursor = 0;
            self.span_start = 0;
        }
        let slot = self.write_cursor;
        let chunk = (slot / QUERY_CHUNK_SLOTS) as usize;
        let reset = if self.chunk_ready[chunk] {
            None
        } else {
            if self.chunk_has_unread_slots(chunk) && self.try_resolve_pending(retired) {
                *resolved_any = true;
            }
            Some(self.reset_chunk(chunk)?)
        };
        self.slot_reserved = true;
        Some((
            reset,
            DrawQuery {
                pool,
                slot,
                precise: self.precise,
                indexed: self.indexed,
            },
        ))
    }

    /// Note that the query in the reserved `slot` started in submission `submission_id`, which
    /// is what its result has to be waited for.
    fn note_begun(&mut self, slot: u32, submission_id: u64) {
        debug_assert!(self.slot_reserved && slot == self.write_cursor);
        self.slot_reserved = false;
        self.write_cursor = slot + 1;
        if self.write_cursor % QUERY_CHUNK_SLOTS == 0 {
            // Chunk is now full; next wrap back into this chunk must drain & reset it.
            self.chunk_ready[(slot / QUERY_CHUNK_SLOTS) as usize] = false;
        }
        self.last_draw_sub_id = self.last_draw_sub_id.max(submission_id);
    }

    /// Give the reserved `slot` back, unless its query started. The reset of its chunk was
    /// recorded anyway, so the next draw can have it as is.
    const fn release_slot(&mut self, slot: u32) {
        if self.write_cursor == slot {
            self.slot_reserved = false;
        }
    }

    /// Seal the current span into an [`AsyncCounterSpan`] without stalling GPU.
    fn report_async(&mut self, divisor: f64) -> Arc<AsyncCounterSpan> {
        let tail = (self.write_cursor > self.span_start)
            .then_some((self.span_start, self.write_cursor - self.span_start));
        let segments = SpanSegments::from_open(&mut self.open_segments, tail);
        self.span_start = self.write_cursor;
        let base_raw = std::mem::take(&mut self.open_accumulated);

        let prev = if self.clear_pending {
            self.clear_pending = false;
            self.last_span = None;
            None
        } else {
            self.last_span.clone()
        };

        if segments.is_empty() && base_raw == 0 {
            let span = prev.unwrap_or_else(|| AsyncCounterSpan::resolved_immediate(0));
            self.last_span = Some(Arc::clone(&span));
            return span;
        }

        let own_sub = if segments.is_empty() {
            0
        } else {
            self.last_draw_sub_id
        };
        let prev_max_sub = prev.as_ref().map_or(0, |p| {
            if p.is_resolved() {
                0
            } else {
                p.max_submission_id
            }
        });
        let max_submission_id = own_sub.max(prev_max_sub);

        self.prune_resolved();
        let span = if let Some(mut recycled) = self.take_recycled_span() {
            let inner = Arc::get_mut(&mut recycled).expect("recycled span is uniquely owned");
            inner.base_raw = base_raw;
            inner.segments = segments;
            inner.submission_id = self.last_draw_sub_id;
            inner.max_submission_id = max_submission_id;
            let old_prev = std::mem::replace(inner.prev.get_mut(), prev);
            drop_span_chain(old_prev);
            inner.divisor = divisor;
            *inner.resolved.get_mut() = false;
            *inner.value.get_mut() = 0;
            *inner.reduced_pred_slot.get_mut() = 0;
            recycled
        } else {
            Arc::new(AsyncCounterSpan {
                pool: self.pool.clone(),
                base_raw,
                segments,
                submission_id: self.last_draw_sub_id,
                max_submission_id,
                prev: parking_lot::Mutex::new(prev),
                divisor,
                resolved: AtomicBool::new(false),
                value: AtomicU64::new(0),
                reduced_pred_slot: AtomicU32::new(0),
                resolve_lock: parking_lot::Mutex::new(()),
            })
        };
        self.pending_spans.push_back(Arc::clone(&span));
        self.last_span = Some(Arc::clone(&span));
        span
    }

    fn reset(&mut self) {
        self.open_segments.clear();
        self.open_accumulated = 0;
        self.reset_epoch = self.reset_epoch.wrapping_add(1);
        self.span_start = self.write_cursor;
        self.clear_pending = true;
        self.last_span = None;
        self.prune_resolved();
    }
}

impl VulkanCounters {
    /// Creates the counter manager, allocating 131,072-slot ring query pools
    /// for each device-supported counter type.
    ///
    /// # Errors
    ///
    /// Returns [`VulkanError`] if a query pool cannot be created.
    pub fn new(device: &Arc<VulkanDevice>) -> Result<Self, VulkanError> {
        let make_pool =
            |counter_type: CounterType| -> Result<Option<Arc<VulkanQueryPool>>, VulkanError> {
                if counter_type_supported(device, counter_type) {
                    let (query_type, stats) = query_type_for(counter_type);
                    Ok(Some(Arc::new(VulkanQueryPool::new(
                        Arc::clone(device),
                        query_type,
                        QUERY_POOL_SLOTS,
                        stats,
                    )?)))
                } else {
                    Ok(None)
                }
            };
        let new_counter =
            |pool: Option<Arc<VulkanQueryPool>>, precise: bool, indexed: bool| RegularCounter {
                pool,
                active: false,
                precise,
                indexed,
                write_cursor: 0,
                slot_reserved: false,
                span_start: 0,
                last_draw_sub_id: 0,
                open_segments: Vec::new(),
                open_accumulated: 0,
                reset_epoch: 0,
                chunk_ready: [false; QUERY_NUM_CHUNKS],
                pending_spans: VecDeque::new(),
                recyclable_spans: VecDeque::new(),
                last_span: None,
                clear_pending: false,
            };
        // Prefer `TRANSFORM_FEEDBACK_STREAM_EXT` index 1 (`primitives_generated`)
        // for `PrimitivesGenerated` when supported so both VS-only and GS draws
        // report exact hardware primitive counts; otherwise fall back to dual
        // `INPUT_ASSEMBLY_PRIMITIVES | GEOMETRY_SHADER_PRIMITIVES` pipeline stats.
        let (prims_pool, prims_indexed) = if device.transform_feedback_queries_supported() {
            (
                Some(Arc::new(VulkanQueryPool::new_with_tf_index(
                    Arc::clone(device),
                    vk::QueryType::TRANSFORM_FEEDBACK_STREAM_EXT,
                    QUERY_POOL_SLOTS,
                    vk::QueryPipelineStatisticFlags::empty(),
                    1,
                )?)),
                true,
            )
        } else {
            (make_pool(CounterType::PrimitivesGenerated)?, false)
        };
        let occ_pool = make_pool(CounterType::SamplesPassed)?;
        let occlusion_pool_handle = occ_pool
            .as_ref()
            .map_or(vk::QueryPool::null(), |p| p.handle());
        let ready = Arc::new(CounterReadyState::new());
        device.register_primary_counters(Arc::clone(&ready));
        Ok(Self {
            device: Arc::clone(device),
            ready,
            drain_due: AtomicBool::new(false),
            drain_urgent: AtomicBool::new(false),
            occlusion_pool_handle,
            inner: Mutex::new(CountersInner {
                occlusion: new_counter(occ_pool, device.occlusion_query_precise_supported(), false),
                primitives: new_counter(prims_pool, false, prims_indexed),
                transform_feedback: new_counter(
                    make_pool(CounterType::TransformFeedbackPrimitivesWritten)?,
                    false,
                    true,
                ),
            }),
        })
    }

    /// Publishes the earliest front pending submission ID across all three
    /// counter queues (`u64::MAX` when empty) for lock-free `update_counters()`.
    fn publish_min_pending_sub(&self, inner: &CountersInner) {
        let mut min_sub = u64::MAX;
        for c in [
            &inner.occlusion,
            &inner.primitives,
            &inner.transform_feedback,
        ] {
            if let Some(front) = c.pending_spans.front() {
                let sub = if front.is_resolved() {
                    0
                } else {
                    front.max_submission_id
                };
                min_sub = min_sub.min(sub);
            }
        }
        self.ready.min_pending_sub.store(min_sub, Ordering::Release);
    }

    /// Lock-free handle of the hardware occlusion query pool, if supported.
    #[must_use]
    pub const fn occlusion_pool_handle(&self) -> vk::QueryPool {
        self.occlusion_pool_handle
    }

    /// The counters that are active: bit 0 for passed samples, bit 1 for generated
    /// primitives, and bit 2 for primitives written by transform feedback.
    #[inline]
    #[must_use]
    pub fn active_mask(&self) -> u8 {
        self.ready.active_mask.load(Ordering::Acquire)
    }

    /// Lock-free check for whether [`Self::update_counters`] has completed
    /// counter spans or a newly retired submission to reclaim.
    ///
    /// Never acquires `self.inner` or the device's `CommandRecorder` mutex.
    #[must_use]
    pub fn has_ready_counters(&self) -> bool {
        const COUNTER_POLL_INTERVAL_US: u64 = 200;
        if self.ready.immediate_resolve_seq.load(Ordering::Acquire)
            > self.ready.flushed_immediate_seq.load(Ordering::Acquire)
        {
            return true;
        }
        if self.active_mask() == 0 {
            return false;
        }
        if self.device.timeline_semaphore() == vk::Semaphore::null() {
            return true;
        }
        let retired = self.device.poll_retired_submission_throttled_us(
            COUNTER_POLL_INTERVAL_US,
            &self.ready.last_counter_poll_us,
        );
        self.ready.is_ready_for_retired(retired)
    }

    /// Start counting for `counter_type`, if the device supports it.
    ///
    /// # Panics
    ///
    /// Panics if the counter lock is poisoned.
    pub(crate) fn activate(&self, counter_type: CounterType) {
        let mut inner = self.inner.lock().expect("counter lock");
        self.activate_locked(inner.counter_mut(counter_type), counter_type);
    }

    fn activate_locked(&self, counter: &mut RegularCounter, counter_type: CounterType) {
        if counter.pool.is_some() && !counter.active {
            counter.active = true;
            self.ready
                .active_mask
                .fetch_or(counter_bit(counter_type), Ordering::Release);
        }
    }

    /// Whether [`Self::drain_blocked_chunks`] should run before the next draw.
    ///
    /// Defers lookahead pre-reset drains while a render pass is open so active
    /// frames do not break a render pass mid-pass for a future chunk; triggers
    /// immediately once outside a render pass or when the next slot itself is
    /// blocked (`drain_urgent`).
    #[inline]
    #[must_use]
    pub(crate) fn drain_due(&self) -> bool {
        if !self.drain_due.load(Ordering::Acquire) {
            return false;
        }
        !self.device.in_render_pass_fast() || self.drain_urgent.load(Ordering::Acquire)
    }

    /// Read the results that resetting the next chunk of each counter would destroy,
    /// waiting for the GPU if necessary. Only counters that already used their whole ring
    /// have any.
    ///
    /// The recorder must not be locked, since this may submit the open command buffer.
    ///
    /// # Panics
    ///
    /// Panics if the counter lock is poisoned.
    pub(crate) fn drain_blocked_chunks(&self) {
        self.drain_due.store(false, Ordering::Release);
        self.drain_urgent.store(false, Ordering::Release);
        let in_pass = self.device.in_render_pass_fast();
        let retired = self.device.retired_submission_id_fast();
        let mut resolved_nonblocking = false;
        for counter_type in COUNTER_TYPES {
            let (blocking_spans, open) = {
                let mut inner = self.inner.lock().expect("counter lock");
                let counter = inner.counter_mut(counter_type);
                if in_pass && !counter.next_slot_chunk_blocked() {
                    let mut published = false;
                    if let Some(chunk) = counter.chunk_to_reset() {
                        if counter.chunk_has_unread_slots(chunk) {
                            if counter.try_resolve_pending(retired) {
                                resolved_nonblocking = true;
                                published = true;
                            }
                            if counter.chunk_has_unread_slots(chunk) {
                                self.drain_due.store(true, Ordering::Release);
                            }
                        }
                    }
                    if published {
                        self.publish_min_pending_sub(&inner);
                    }
                    drop(inner);
                    continue;
                }
                let spans = counter.spans_blocking_next_chunk();
                let open = counter.take_open_segments_blocking_next_chunk();
                self.publish_min_pending_sub(&inner);
                drop(inner);
                (spans, open)
            };
            for span in blocking_spans {
                if span.try_resolve().is_none() {
                    let t0 = qry_diag_enabled().then(std::time::Instant::now);
                    let _ = span.flush_and_resolve();
                    if let Some(t0) = t0 {
                        QRY_WAIT_WRAP_SPAN_CNT.fetch_add(1, Ordering::Relaxed);
                        QRY_WAIT_WRAP_SPAN_NS.fetch_add(
                            u64::try_from(t0.elapsed().as_nanos()).unwrap_or(u64::MAX),
                            Ordering::Relaxed,
                        );
                    }
                }
            }
            let Some((pool, segs, draw_sub_id, epoch)) = open else {
                continue;
            };
            // This ends the open query as well if it is in one of these segments.
            if self.device.retired_submission_id_fast() < draw_sub_id {
                let t0 = qry_diag_enabled().then(std::time::Instant::now);
                let _ = self.device.wait_or_flush_submission_tagged(draw_sub_id, 6);
                if let Some(t0) = t0 {
                    QRY_WAIT_WRAP_OPEN_CNT.fetch_add(1, Ordering::Relaxed);
                    QRY_WAIT_WRAP_OPEN_NS.fetch_add(
                        u64::try_from(t0.elapsed().as_nanos()).unwrap_or(u64::MAX),
                        Ordering::Relaxed,
                    );
                }
            }
            let mut sum = 0u64;
            for (first, count) in segs {
                if let Ok(s) = pool.sum_range(first, count) {
                    sum = sum.saturating_add(s);
                }
            }
            let mut inner = self.inner.lock().expect("counter lock");
            let counter = inner.counter_mut(counter_type);
            if counter.reset_epoch == epoch {
                counter.open_accumulated = counter.open_accumulated.saturating_add(sum);
            }
            drop(inner);
        }
        if resolved_nonblocking {
            self.ready
                .resolved_counter_gen
                .fetch_add(1, Ordering::Release);
        }
    }

    /// Reserve a query for each counter in `missing_mask` that is active, to be started in
    /// the next render pass, or the open one.
    ///
    /// With `in_pass`, a render pass is open that would have to end for any reset, so there
    /// are only the ones that a query cannot do without. Otherwise, chunks that will be
    /// needed soon are reset as well.
    ///
    /// The caller has to record all resets, even if the draw is given up and the queries
    /// are dropped.
    ///
    /// # Panics
    ///
    /// Panics if the counter lock is poisoned.
    #[must_use]
    pub(crate) fn begin_rp_queries(&self, missing_mask: u8, in_pass: bool) -> RpQueryBatch<'_> {
        let mut batch = RpQueryBatch::default();
        let missing = COUNTER_TYPES
            .into_iter()
            .filter(|&counter_type| missing_mask & counter_bit(counter_type) != 0);
        let retired = self.device.retired_submission_id_fast();
        let mut resolved_any = false;
        let mut inner = self.inner.lock().expect("counter lock");
        for counter_type in missing.clone() {
            if let Some((reset, query)) = inner
                .counter_mut(counter_type)
                .take_slot(retired, &mut resolved_any)
            {
                if let Some(reset) = reset {
                    batch.push_reset(reset);
                }
                batch.queries[counter_index(counter_type)] = Some(ReservedQuery {
                    counters: &self.inner,
                    active: ActiveRpQuery {
                        query,
                        counter_type,
                    },
                });
            }
        }
        let resets_allowed = !in_pass || batch.reset_len > 0;
        for counter_type in missing {
            let counter = inner.counter_mut(counter_type);
            let Some(chunk) = counter.chunk_to_reset() else {
                continue;
            };
            if counter.chunk_has_unread_slots(chunk) && counter.try_resolve_pending(retired) {
                resolved_any = true;
            }
            if counter.chunk_has_unread_slots(chunk) {
                self.drain_due.store(true, Ordering::Release);
                if counter.next_slot_chunk_blocked() {
                    self.drain_urgent.store(true, Ordering::Release);
                }
            } else if resets_allowed {
                if let Some(reset) = counter.reset_chunk(chunk) {
                    batch.push_reset(reset);
                }
            }
        }
        if resolved_any {
            self.publish_min_pending_sub(&inner);
        }
        drop(inner);
        if resolved_any {
            self.ready
                .resolved_counter_gen
                .fetch_add(1, Ordering::Release);
        }
        batch
    }

    /// Seal the current counter span for `counter_type` into an asynchronous
    /// [`AsyncCounterSpan`] with zero mid-frame GPU stalls.
    ///
    /// The open query of the counter has to be ended before, if there is one.
    ///
    /// # Panics
    ///
    /// Panics if the counter lock is poisoned.
    #[must_use]
    #[allow(clippy::significant_drop_tightening)]
    pub(crate) fn report_async(
        &self,
        counter_type: CounterType,
        divisor: f64,
    ) -> Arc<AsyncCounterSpan> {
        let mut inner = self.inner.lock().expect("counter lock");
        let target = inner.counter_mut(counter_type);
        self.activate_locked(target, counter_type);
        let span = target.report_async(divisor);
        self.publish_min_pending_sub(&inner);
        drop(inner);
        if !span.is_resolved() {
            // Publish AFTER `publish_min_pending_sub` so readers loading
            // `pending_span_gen` then `min_pending_sub` always see the new min.
            // Pre-resolved (0-draw) spans are published directly on `gal-render`
            // by `BatchStream` right after `ThreadedCounterEvent::slot.set()`,
            // avoiding a `try_claim_counter_update() -> RenderCmd::UpdateCounters`
            // round-trip for every batch of immediate counters.
            self.ready.pending_span_gen.fetch_add(1, Ordering::Release);
        }
        span
    }

    /// Synchronously report and resolve `counter_type` (used by unit tests and
    /// explicit synchronous callers).
    #[must_use]
    pub fn report(&self, counter_type: CounterType, divisor: f64) -> u64 {
        self.report_async(counter_type, divisor).flush_and_resolve()
    }

    /// Non-blockingly poll signaled GPU fences and resolve any completed
    /// pending counter spans so their results are ready for guest writeback.
    ///
    /// # Panics
    ///
    /// Panics if the counter lock is poisoned.
    pub fn update_counters(&self) {
        let imm_seq = self.ready.immediate_resolve_seq.load(Ordering::Acquire);
        if imm_seq > self.ready.flushed_immediate_seq.load(Ordering::Acquire) {
            self.ready
                .flushed_immediate_seq
                .fetch_max(imm_seq, Ordering::Release);
            self.ready
                .enqueued_immediate_seq
                .fetch_max(imm_seq, Ordering::Release);
            self.ready
                .resolved_counter_gen
                .fetch_add(1, Ordering::Release);
        }
        if self.active_mask() == 0 {
            return;
        }
        // Poll the timeline semaphore (lock-free, 20 us throttled) or fences so
        // `retired` stays fresh even while the guest spin-waits between submits.
        let mut retired = self.device.reclaim_nonblocking_throttled();
        // Whenever a newly retired submission has not yet been reclaimed on the
        // command recorder, run `reclaim_nonblocking()` so `ReadbackRing`
        // callbacks and deferred drops never starve while the guest polls.
        if retired > self.ready.last_reclaimed_sub.load(Ordering::Acquire) {
            retired = self.device.reclaim_nonblocking();
            self.ready
                .last_reclaimed_sub
                .fetch_max(retired, Ordering::Release);
        }
        let min_sub = self.ready.min_pending_sub.load(Ordering::Acquire);
        if min_sub == u64::MAX || retired < min_sub {
            return;
        }
        let mut inner = self.inner.lock().expect("counter lock");
        let mut resolved_any = inner.occlusion.try_resolve_pending(retired);
        resolved_any |= inner.primitives.try_resolve_pending(retired);
        resolved_any |= inner.transform_feedback.try_resolve_pending(retired);
        self.publish_min_pending_sub(&inner);
        drop(inner);
        if resolved_any {
            self.ready
                .resolved_counter_gen
                .fetch_add(1, Ordering::Release);
        }
    }

    /// Discards the current span and zeroes the running total at the next report
    /// for `counter_type`.
    ///
    /// The open query of the counter has to be ended before, if there is one.
    ///
    /// # Panics
    ///
    /// Panics if the counter lock is poisoned.
    pub fn reset(&self, counter_type: CounterType) {
        let mut inner = self.inner.lock().expect("counter lock");
        let target = inner.counter_mut(counter_type);
        target.reset();
        self.activate_locked(target, counter_type);
        self.publish_min_pending_sub(&inner);
        drop(inner);
    }
}

#[cfg(test)]
mod tests {
    use super::{
        VulkanCounters, VulkanQueryPool, accumulate, counter_type_supported, query_type_for,
    };
    use crate::renderer::VulkanRenderer;
    use ash::vk;
    use ryujinx_graphics_gal::CounterType;
    use std::sync::Arc;

    #[test]
    fn accumulate_matches_ceil_division() {
        assert_eq!(accumulate(0, 7, 1.0), 7);
        assert_eq!(accumulate(10, 3, 1.0), 13);
        assert_eq!(accumulate(0, 1, 4.0), 1);
        assert_eq!(accumulate(0, 4, 4.0), 1);
        assert_eq!(accumulate(0, 5, 4.0), 2);
        assert_eq!(accumulate(2, 8, 4.0), 4);
    }

    #[test]
    fn counter_type_maps_to_the_expected_query_type() {
        assert_eq!(
            query_type_for(CounterType::SamplesPassed),
            (
                vk::QueryType::OCCLUSION,
                vk::QueryPipelineStatisticFlags::empty()
            )
        );
        assert_eq!(
            query_type_for(CounterType::PrimitivesGenerated),
            (
                vk::QueryType::PIPELINE_STATISTICS,
                vk::QueryPipelineStatisticFlags::INPUT_ASSEMBLY_PRIMITIVES
                    | vk::QueryPipelineStatisticFlags::GEOMETRY_SHADER_PRIMITIVES
            )
        );
        assert_eq!(
            query_type_for(CounterType::TransformFeedbackPrimitivesWritten),
            (
                vk::QueryType::TRANSFORM_FEEDBACK_STREAM_EXT,
                vk::QueryPipelineStatisticFlags::empty()
            )
        );
    }

    #[test]
    fn occlusion_query_with_no_draw_reads_back_zero() {
        let Ok(renderer) = VulkanRenderer::new() else {
            eprintln!("skipping: Vulkan unavailable");
            return;
        };
        let device = Arc::clone(renderer.device());

        let pool = VulkanQueryPool::new(
            Arc::clone(&device),
            vk::QueryType::OCCLUSION,
            1,
            vk::QueryPipelineStatisticFlags::empty(),
        )
        .expect("create occlusion query pool");
        assert_eq!(pool.count(), 1);
        assert_eq!(pool.query_type(), vk::QueryType::OCCLUSION);

        device
            .one_time_submit(|cmd| {
                pool.cmd_reset(cmd, 0, 1);
                pool.cmd_begin(cmd, 0, false);
                pool.cmd_end(cmd, 0);
            })
            .expect("submit query command buffer");

        assert_eq!(
            pool.get_result(0).expect("read query result"),
            0,
            "a no-draw occlusion query reads back 0 samples",
        );
    }

    #[test]
    fn primitives_generated_pool_reads_zero_when_supported() {
        let Ok(renderer) = VulkanRenderer::new() else {
            eprintln!("skipping: Vulkan unavailable");
            return;
        };
        let device = Arc::clone(renderer.device());

        if !counter_type_supported(&device, CounterType::PrimitivesGenerated) {
            eprintln!("skipping: pipeline-statistics queries unsupported");
            return;
        }

        let (query_type, stats) = query_type_for(CounterType::PrimitivesGenerated);
        let pool = VulkanQueryPool::new(Arc::clone(&device), query_type, 1, stats)
            .expect("create pipeline-statistics query pool");

        device
            .one_time_submit(|cmd| {
                pool.cmd_reset(cmd, 0, 1);
                pool.cmd_begin(cmd, 0, false);
                pool.cmd_end(cmd, 0);
            })
            .expect("submit query command buffer");

        assert_eq!(
            pool.get_result(0).expect("read query result"),
            0,
            "no draws -> 0 primitives generated",
        );
    }

    #[test]
    fn every_counter_type_reports_zero_with_no_draws() {
        let Ok(renderer) = VulkanRenderer::new() else {
            eprintln!("skipping: Vulkan unavailable");
            return;
        };
        let counters = VulkanCounters::new(renderer.device()).expect("create counters");

        for counter_type in [
            CounterType::SamplesPassed,
            CounterType::PrimitivesGenerated,
            CounterType::TransformFeedbackPrimitivesWritten,
        ] {
            assert_eq!(counters.report(counter_type, 1.0), 0);
            counters.reset(counter_type);
            assert_eq!(counters.report(counter_type, 1.0), 0);
        }
    }

    #[test]
    fn query_ring_wrap_beyond_pool_capacity_drains_open_segments_cleanly() {
        let Ok(renderer) = VulkanRenderer::new() else {
            eprintln!("skipping: Vulkan unavailable");
            return;
        };
        let device = Arc::clone(renderer.device());
        let counters = VulkanCounters::new(&device).expect("create counters");
        counters.reset(CounterType::SamplesPassed);

        let dev = device.device();
        // Record > QUERY_POOL_SLOTS consecutive queries without an
        // intervening `report()` so the ring wraps back into chunk 0.
        // Without draining open segments before `vkCmdResetQueryPool`,
        // `report()` would wait on reset-but-unwritten slots and trigger a
        // 3-second driver timeout -> VK_ERROR_DEVICE_LOST on Intel Iris Xe.
        let mut drains = 0;
        for query_idx in 0..super::QUERY_POOL_SLOTS + 128 {
            if counters.drain_due() {
                counters.drain_blocked_chunks();
                drains += 1;
            }
            let mut rec = device.recorder();
            let (_, cmd) = rec.ensure_recording(&device).expect("ensure recording");
            let mut batch = counters.begin_rp_queries(super::BIT_OCC, false);
            assert_eq!(batch.mask(), super::BIT_OCC, "query {query_idx} has a slot");
            for &(pool, first, count) in batch.resets() {
                // SAFETY: `cmd` is recording outside a render pass.
                unsafe { dev.cmd_reset_query_pool(cmd, pool, first, count) };
            }
            for reserved in batch.take_queries() {
                let q = reserved.active.query;
                // SAFETY: `cmd` is recording; slot was reset above.
                unsafe {
                    dev.cmd_begin_query(cmd, q.pool, q.slot, vk::QueryControlFlags::empty());
                    dev.cmd_end_query(cmd, q.pool, q.slot);
                }
                reserved.note_begun(rec.current_submission_id());
            }
            if query_idx % 256 == 255 {
                rec.flush(&device).expect("flush batch");
            }
        }
        assert_eq!(drains, 1, "only wrapping into the open span needs a drain");

        assert_eq!(
            counters.report(CounterType::SamplesPassed, 1.0),
            0,
            "a span longer than the ring must drain and resolve without device lost"
        );
        // Confirm the Vulkan device is still 100% healthy.
        device.flush_and_wait().expect("device must stay healthy");
    }

    #[test]
    fn next_query_chunk_is_reset_early_but_never_for_an_open_pass() {
        let Ok(renderer) = VulkanRenderer::new() else {
            eprintln!("skipping: Vulkan unavailable");
            return;
        };
        let counters = VulkanCounters::new(renderer.device()).expect("create counters");
        assert_eq!(counters.active_mask(), 0);
        counters.reset(CounterType::SamplesPassed);
        assert_eq!(counters.active_mask(), super::BIT_OCC);

        let resets = |in_pass: bool| -> Vec<(u32, u32)> {
            let mut batch = counters.begin_rp_queries(0b111, in_pass);
            assert_eq!(batch.mask(), super::BIT_OCC, "only for active counters");
            for reserved in batch.take_queries() {
                reserved.note_begun(1);
            }
            batch
                .resets()
                .iter()
                .map(|&(_, first, count)| (first, count))
                .collect()
        };
        let chunk = super::QUERY_CHUNK_SLOTS;
        assert_eq!(resets(true), [(0, chunk)], "a query needs its chunk reset");
        for _ in 1..chunk - super::QUERY_PRE_RESET_SLOTS {
            assert_eq!(resets(false), []);
        }
        // The second chunk is due from here on.
        assert_eq!(resets(true), [], "the open pass can go on");
        assert_eq!(resets(false), [(chunk, chunk)]);
        for _ in 0..super::QUERY_PRE_RESET_SLOTS {
            assert_eq!(resets(true), [], "nor does it end between chunks");
        }
        // None of these queries were recorded, so nothing may wait for them.
        counters.reset(CounterType::SamplesPassed);
    }

    #[test]
    fn draws_that_bail_out_give_their_query_slot_back() {
        let Ok(renderer) = VulkanRenderer::new() else {
            eprintln!("skipping: Vulkan unavailable");
            return;
        };
        let counters = VulkanCounters::new(renderer.device()).expect("create counters");
        counters.reset(CounterType::SamplesPassed);
        let (chunk, all) = (super::QUERY_CHUNK_SLOTS, super::QUERY_POOL_SLOTS);
        for (cursor, slot) in [
            (0, 0),
            (5, 5),
            (chunk - 1, chunk - 1),
            (all - 1, all - 1),
            (all, 0),
        ] {
            {
                let mut inner = counters.inner.lock().expect("counter lock");
                inner.occlusion.write_cursor = cursor;
                inner.occlusion.span_start = cursor;
            }
            for attempt in 0..3 {
                let batch = counters.begin_rp_queries(super::BIT_OCC, false);
                let reserved = batch.queries[0].as_ref().expect("a slot is free");
                assert_eq!(reserved.active.query.slot, slot, "attempt {attempt}");
                assert!(
                    attempt == 0 || batch.resets().is_empty(),
                    "its chunk stays reset"
                );
                // Nobody else gets the slot meanwhile, and reports leave it out.
                assert_eq!(counters.begin_rp_queries(super::BIT_OCC, false).mask(), 0);
                let span = counters.report_async(CounterType::SamplesPassed, 1.0);
                assert!(span.segments.is_empty(), "{:?}", span.segments);
                assert!(span.is_resolved());
            }
            let span = counters.report_async(CounterType::SamplesPassed, 1.0);
            assert!(span.segments.is_empty(), "{:?}", span.segments);
            let inner = counters.inner.lock().expect("counter lock");
            assert!(!inner.occlusion.slot_reserved);
            assert!(inner.occlusion.pending_spans.is_empty());
            drop(inner);
        }

        // A panic between the two gives it back as well.
        let panicked = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let _batch = counters.begin_rp_queries(super::BIT_OCC, false);
            panic!("the draw panics, as this test expects");
        }));
        assert!(panicked.is_err());
        let batch = counters.begin_rp_queries(super::BIT_OCC, false);
        assert_eq!(batch.mask(), super::BIT_OCC);
    }

    #[test]
    fn queries_belong_to_the_submission_that_they_start_in() {
        let Ok(renderer) = VulkanRenderer::new() else {
            eprintln!("skipping: Vulkan unavailable");
            return;
        };
        let device = Arc::clone(renderer.device());
        let counters = VulkanCounters::new(&device).expect("create counters");
        counters.reset(CounterType::SamplesPassed);

        let mut rec = device.recorder();
        rec.ensure_recording(&device).expect("ensure recording");
        let reserved_in = rec.current_submission_id();
        let mut batch = counters.begin_rp_queries(super::BIT_OCC, false);
        rec.record_query_resets(&device, batch.resets())
            .expect("reset queries");
        // Somebody submits the command buffer while the draw waits for the recorder.
        rec.flush(&device).expect("flush");
        let (_, cmd) = rec.ensure_recording(&device).expect("ensure recording");
        let begun_in = rec.current_submission_id();
        assert!(begun_in > reserved_in);
        for reserved in batch.take_queries() {
            let q = reserved.active.query;
            // SAFETY: `cmd` is recording, and the slot was reset in the last submission.
            unsafe {
                let dev = device.device();
                dev.cmd_begin_query(cmd, q.pool, q.slot, vk::QueryControlFlags::empty());
                dev.cmd_end_query(cmd, q.pool, q.slot);
            }
            reserved.note_begun(begun_in);
        }
        drop(rec);

        let span = counters.report_async(CounterType::SamplesPassed, 1.0);
        assert_eq!(span.segments.single(), Some((0, 1)));
        assert_eq!(span.submission_id, begun_in);
        assert_eq!(span.max_submission_id, begun_in);
        device
            .wait_or_flush_submission_tagged(reserved_in, 6)
            .expect("wait for the reset");
        assert_eq!(span.try_resolve(), None, "the query is not submitted yet");
        assert_eq!(span.flush_and_resolve(), 0);
        assert!(device.retired_submission_id_fast() >= begun_in);
    }

    #[test]
    fn retired_queries_without_a_result_do_not_block() {
        let Ok(renderer) = VulkanRenderer::new() else {
            eprintln!("skipping: Vulkan unavailable");
            return;
        };
        let device = Arc::clone(renderer.device());
        for counter_type in super::COUNTER_TYPES {
            let counters = Arc::new(VulkanCounters::new(&device).expect("create counters"));
            counters.reset(counter_type);
            if counters.active_mask() == 0 {
                eprintln!("skipping {counter_type:?}: unsupported");
                continue;
            }
            let pool = {
                let mut inner = counters.inner.lock().expect("counter lock");
                Arc::clone(inner.counter_mut(counter_type).pool.as_ref().expect("pool"))
            };
            let mut rec = device.recorder();
            let (_, cmd) = rec.ensure_recording(&device).expect("ensure recording");
            for slot in 0..3 {
                let mut batch = counters.begin_rp_queries(super::counter_bit(counter_type), false);
                rec.record_query_resets(&device, batch.resets())
                    .expect("reset queries");
                for reserved in batch.take_queries() {
                    // The one in the middle only claims to have started.
                    if slot != 1 {
                        pool.cmd_begin(cmd, slot, false);
                        pool.cmd_end(cmd, slot);
                    }
                    reserved.note_begun(rec.current_submission_id());
                }
            }
            drop(rec);
            let span = counters.report_async(counter_type, 1.0);
            assert_eq!(span.segments.single(), Some((0, 3)));

            let (done_tx, done) = std::sync::mpsc::channel();
            std::thread::spawn(move || done_tx.send(span.flush_and_resolve()));
            let total = done
                .recv_timeout(std::time::Duration::from_secs(20))
                .expect("waits for a query that never started");
            assert_eq!(total, 0);
            let mut values = [7; 3];
            let unavailable = pool.read_range_into(0, &mut values).expect("read results");
            assert_eq!((unavailable, values), (1, [0; 3]));
        }
    }

    #[test]
    fn deep_counter_span_chain_resolves_and_drops_without_stack_overflow() {
        use super::{AsyncCounterSpan, SpanSegments};
        use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64};

        // Run on a tiny 256 KiB stack so any recursive Drop / resolve over
        // 50,000 chained spans immediately triggers a stack overflow.
        let handle = std::thread::Builder::new()
            .name("counter-chain-test".to_owned())
            .stack_size(256 * 1024)
            .spawn(|| {
                let make_chain = |n: usize| -> Arc<AsyncCounterSpan> {
                    let mut cur: Option<Arc<AsyncCounterSpan>> = None;
                    for _ in 0..n {
                        cur = Some(Arc::new(AsyncCounterSpan {
                            pool: None,
                            base_raw: 1,
                            segments: SpanSegments::Empty,
                            submission_id: 0,
                            max_submission_id: 0,
                            prev: parking_lot::Mutex::new(cur),
                            divisor: 1.0,
                            resolved: AtomicBool::new(false),
                            value: AtomicU64::new(0),
                            reduced_pred_slot: AtomicU32::new(0),
                            resolve_lock: parking_lot::Mutex::new(()),
                        }));
                    }
                    cur.expect("non-empty chain")
                };

                // 1. Unresolved 50,000-node chain drops iteratively in O(1) stack.
                let unresolved = make_chain(50_000);
                drop(unresolved);

                // 2. Iterative `try_resolve` sums all 50,000 spans and detaches `prev`.
                let via_try = make_chain(50_000);
                assert_eq!(via_try.try_resolve(), Some(50_000));
                assert!(
                    via_try.prev.lock().is_none(),
                    "resolved span must detach prev chain to prevent memory leaks"
                );

                // 3. Iterative `flush_and_resolve` sums all 50,000 spans and detaches `prev`.
                let via_flush = make_chain(50_000);
                assert_eq!(via_flush.flush_and_resolve(), 50_000);
                assert!(
                    via_flush.prev.lock().is_none(),
                    "flush-resolved span must detach prev chain"
                );
            })
            .expect("spawn counter-chain-test thread");
        handle
            .join()
            .expect("counter-chain-test must not overflow stack");
    }

    #[test]
    fn async_counter_span_resolved_value_is_read_only_and_lock_free() {
        use super::{AsyncCounterSpan, SpanSegments};
        use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64};

        // `resolved_immediate` publishes `resolved == true` immediately.
        let immediate = AsyncCounterSpan::resolved_immediate(42);
        assert!(immediate.is_resolved());
        assert_eq!(immediate.resolved_value(), Some(42));

        // Unresolved span returns `None` from `resolved_value()` without
        // mutating state or triggering query readback.
        let pending = AsyncCounterSpan {
            pool: None,
            base_raw: 77,
            segments: SpanSegments::Empty,
            submission_id: 0,
            max_submission_id: 0,
            prev: parking_lot::Mutex::new(None),
            divisor: 1.0,
            resolved: AtomicBool::new(false),
            value: AtomicU64::new(0),
            reduced_pred_slot: AtomicU32::new(0),
            resolve_lock: parking_lot::Mutex::new(()),
        };
        assert_eq!(pending.resolved_value(), None);
        assert!(
            !pending.is_resolved(),
            "resolved_value must stay read-only and never resolve an unresolved span"
        );

        // Once resolved via `finish_readback`, `resolved_value()` returns the cached total.
        assert_eq!(pending.finish_readback(10), 87);
        assert!(pending.is_resolved());
        assert_eq!(pending.resolved_value(), Some(87));
    }

    #[test]
    fn regular_counter_recycles_resolved_async_counter_spans_in_place() {
        let Ok(renderer) = VulkanRenderer::new() else {
            eprintln!("skipping: Vulkan unavailable");
            return;
        };
        let device = Arc::clone(renderer.device());
        let counters = VulkanCounters::new(&device).expect("create counters");
        counters.reset(CounterType::SamplesPassed);

        let first_ptr = {
            let mut inner = counters.inner.lock().expect("counter lock");
            inner.occlusion.open_accumulated = 11;
            let span = inner.occlusion.report_async(1.0);
            let ptr = Arc::as_ptr(&span).addr();
            assert_eq!(span.try_resolve(), Some(11));
            drop(span);
            inner.occlusion.reset();
            ptr
        };

        let second_ptr = {
            let mut inner = counters.inner.lock().expect("counter lock");
            inner.occlusion.open_accumulated = 29;
            let span = inner.occlusion.report_async(1.0);
            drop(inner);
            let ptr = Arc::as_ptr(&span).addr();
            assert_eq!(span.try_resolve(), Some(29));
            ptr
        };

        assert_eq!(
            second_ptr, first_ptr,
            "resolved AsyncCounterSpan must be recycled in-place without malloc/free"
        );
    }

    #[test]
    fn query_ring_doubled_and_pre_reset_drain_defers_while_in_render_pass() {
        use std::sync::atomic::Ordering;

        assert_eq!(super::QUERY_NUM_CHUNKS, 16);
        assert_eq!(super::QUERY_POOL_SLOTS, 131_072);
        assert_eq!(super::QUERY_PRE_RESET_SLOTS, 256);

        let Ok(renderer) = VulkanRenderer::new() else {
            eprintln!("skipping: Vulkan unavailable");
            return;
        };
        let device = Arc::clone(renderer.device());
        let counters = VulkanCounters::new(&device).expect("create counters");

        counters.drain_due.store(true, Ordering::Release);
        counters.drain_urgent.store(false, Ordering::Release);

        device.set_in_render_pass_fast(true);
        assert!(
            !counters.drain_due(),
            "non-urgent lookahead query drain must wait until the open render pass ends"
        );

        device.set_in_render_pass_fast(false);
        assert!(
            counters.drain_due(),
            "lookahead query drain must fire once outside an open render pass"
        );

        device.set_in_render_pass_fast(true);
        counters.drain_urgent.store(true, Ordering::Release);
        assert!(
            counters.drain_due(),
            "urgent next-slot query drain must fire even while a render pass is open"
        );

        device.set_in_render_pass_fast(false);
    }
}
