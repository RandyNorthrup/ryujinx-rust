// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! Vulkan hardware counter query pools with ring-buffered asynchronous readback.
//!
//! Each supported `CounterType` owns a 16,384-slot `VkQueryPool` split into
//! four 4,096-slot chunks. Draws record into successive pre-reset slots inside
//! the active batched command buffer without ever stalling mid-frame, and
//! `report_async()` captures the recorded slot range + submission ID into an
//! `AsyncCounterSpan` that resolves lock-free once its GPU fence retires.

use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock};

use ash::vk;
use ryujinx_graphics_gal::CounterType;

use crate::VulkanError;
use crate::device::VulkanDevice;

/// Number of chunks dividing each counter query pool for asynchronous ring reuse.
const QUERY_NUM_CHUNKS: usize = 8;
/// Number of query slots reset per chunk (`8192` draws per reset).
const QUERY_CHUNK_SLOTS: u32 = 8192;
/// Total query slots allocated per counter type (`65,536` slots = 8 chunks).
#[allow(clippy::cast_possible_truncation)]
pub(crate) const QUERY_POOL_SLOTS: u32 = QUERY_CHUNK_SLOTS * (QUERY_NUM_CHUNKS as u32);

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

/// Result of reserving one query slot: optional chunk reset, draw query handle,
/// and rollback token.
type TakeSlotResult = (
    Option<(vk::QueryPool, u32, u32)>,
    Option<DrawQuery>,
    Option<QueryRollback>,
);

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

    /// Reads and sums 64-bit results for slots `first..first + count`.
    pub(crate) fn sum_range(&self, first: u32, count: u32) -> Result<u64, VulkanError> {
        if count == 0 {
            return Ok(0);
        }
        let flags = vk::QueryResultFlags::TYPE_64 | vk::QueryResultFlags::WAIT;
        if self.query_type == vk::QueryType::TRANSFORM_FEEDBACK_STREAM_EXT {
            let mut data = vec![[0u64; 2]; count as usize];
            // SAFETY: `first..first + count` is within the pool; each slot is 16 bytes.
            unsafe {
                self.device
                    .device()
                    .get_query_pool_results(self.pool, first, &mut data, flags)
            }?;
            let idx = self.tf_result_index.min(1);
            return Ok(data
                .into_iter()
                .fold(0u64, |acc, pair| acc.saturating_add(pair[idx])));
        }
        if self.query_type == vk::QueryType::PIPELINE_STATISTICS
            && self.pipeline_statistics.as_raw().count_ones() == 2
        {
            let mut data = vec![[0u64; 2]; count as usize];
            // SAFETY: `first..first + count` is within the pool; each slot is 16 bytes.
            unsafe {
                self.device
                    .device()
                    .get_query_pool_results(self.pool, first, &mut data, flags)
            }?;
            return Ok(data.into_iter().fold(0u64, |acc, pair| {
                acc.saturating_add(if pair[1] > 0 { pair[1] } else { pair[0] })
            }));
        }
        let mut data = vec![0u64; count as usize];
        // SAFETY: `first..first + count` is within the pool and submitted before waiting.
        unsafe {
            self.device
                .device()
                .get_query_pool_results(self.pool, first, &mut data, flags)
        }?;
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

/// Rollback metadata for one counter slot reserved by
/// [`VulkanCounters::begin_batched_draw`] so [`VulkanCounters::cancel_batched_draw`]
/// restores ring state bit-for-bit across chunk and wrap boundaries.
#[derive(Clone, Copy, Default)]
struct QueryRollback {
    pool: vk::QueryPool,
    prev_cursor: u32,
    prev_span_start: u32,
    prev_chunk_idx: usize,
    prev_chunk_ready: bool,
    pushed_open_segment: bool,
}

/// Stack-allocated per-draw query resets `(pool, first_slot, count)` and active
/// [`DrawQuery`] handles (zero heap allocations on the draw hot path).
#[derive(Clone, Copy, Default)]
pub struct BatchedDrawQueries {
    resets: [(vk::QueryPool, u32, u32); 3],
    reset_len: usize,
    queries: [DrawQuery; 3],
    query_len: usize,
    rollbacks: [QueryRollback; 3],
    rollback_len: usize,
}

impl BatchedDrawQueries {
    /// Query pool chunk resets to record outside the active render pass.
    #[must_use]
    pub fn resets(&self) -> &[(vk::QueryPool, u32, u32)] {
        &self.resets[..self.reset_len]
    }

    /// Queries to begin/end around the draw command.
    #[must_use]
    pub fn queries(&self) -> &[DrawQuery] {
        &self.queries[..self.query_len]
    }

    const fn push_reset(&mut self, reset: (vk::QueryPool, u32, u32)) {
        if self.reset_len < self.resets.len() {
            self.resets[self.reset_len] = reset;
            self.reset_len += 1;
        }
    }

    const fn push_query(&mut self, query: DrawQuery) {
        if self.query_len < self.queries.len() {
            self.queries[self.query_len] = query;
            self.query_len += 1;
        }
    }

    const fn push_rollback(&mut self, rb: QueryRollback) {
        if self.rollback_len < self.rollbacks.len() {
            self.rollbacks[self.rollback_len] = rb;
            self.rollback_len += 1;
        }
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

/// Asynchronous GPU counter query span resolved lock-free once its owning
/// submission fence retires.
pub(crate) struct AsyncCounterSpan {
    device: Option<Arc<VulkanDevice>>,
    pool: Option<Arc<VulkanQueryPool>>,
    base_raw: u64,
    segments: Vec<(u32, u32)>,
    submission_id: u64,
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
    resolve_lock: Mutex<()>,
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
        Arc::new(Self {
            device: None,
            pool: None,
            base_raw: 0,
            segments: Vec::new(),
            submission_id: 0,
            prev: parking_lot::Mutex::new(None),
            divisor: 1.0,
            resolved: AtomicBool::new(true),
            value: AtomicU64::new(value),
            reduced_pred_slot: AtomicU32::new(0),
            resolve_lock: Mutex::new(()),
        })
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
        for &(first, count) in &self.segments {
            if count == 0 || first.saturating_add(count) > QUERY_POOL_SLOTS {
                return None;
            }
            total = total.saturating_add(count);
        }
        if !(2..=256).contains(&total) {
            return None;
        }
        Some((pool.handle(), self.segments.clone()))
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

    /// Whether any segment in this span overlaps `[chunk_start, chunk_end)`.
    #[must_use]
    fn touches_range(&self, chunk_start: u32, chunk_end: u32) -> bool {
        self.segments.iter().any(|&(start, count)| {
            count > 0 && start < chunk_end && start.saturating_add(count) > chunk_start
        })
    }

    /// Non-blockingly resolves this single span given its already-resolved
    /// predecessor total `prev_val`.
    fn try_resolve_with_prev(&self, prev_val: u64) -> Option<u64> {
        if self.resolved.load(Ordering::Acquire) {
            return Some(self.value.load(Ordering::Relaxed));
        }
        if self.segments.is_empty() {
            let (val, old_prev) = {
                let _guard = self.resolve_lock.lock().expect("span resolve lock");
                if self.resolved.load(Ordering::Acquire) {
                    (self.value.load(Ordering::Relaxed), None)
                } else {
                    let total = accumulate(prev_val, self.base_raw, self.divisor);
                    self.value.store(total, Ordering::Relaxed);
                    self.resolved.store(true, Ordering::Release);
                    (total, self.prev.lock().take())
                }
            };
            drop_span_chain(old_prev);
            return Some(val);
        }
        let device = self.device.as_ref()?;
        let mut retired = device.retired_submission_id_fast();
        if retired < self.submission_id {
            retired = device.reclaim_nonblocking();
        }
        if retired < self.submission_id {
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
            if let Some(device) = &self.device {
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
        for span in chain.into_iter().rev() {
            base_val = span.flush_and_resolve_with_prev(base_val);
        }
        self.flush_and_resolve_with_prev(base_val)
    }

    fn finish_readback(&self, prev_val: u64) -> u64 {
        let (total, old_prev) = {
            let _guard = self.resolve_lock.lock().expect("span resolve lock");
            if self.resolved.load(Ordering::Acquire) {
                return self.value.load(Ordering::Relaxed);
            }
            let mut raw_sum = self.base_raw;
            if let Some(pool) = &self.pool {
                for &(first, count) in &self.segments {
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
        if !prev_zero || self.segments.len() != 1 || self.segments[0].1 != 1 {
            return None;
        }
        let pool = self.pool.as_ref()?;
        if pool.query_type != vk::QueryType::OCCLUSION {
            return None;
        }
        Some((pool.handle(), self.segments[0].0))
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
        if delta.resolved.load(Ordering::Acquire)
            || delta.base_raw != 0
            || delta.segments.len() != 1
            || delta.segments[0].1 != 1
        {
            return None;
        }
        let pool = delta.pool.as_ref()?;
        if pool.query_type != vk::QueryType::OCCLUSION {
            return None;
        }
        Some((pool.handle(), delta.segments[0].0))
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
        for &(first, count) in &self.segments {
            if count == 0 || first.saturating_add(count) > QUERY_POOL_SLOTS {
                return None;
            }
            total = total.saturating_add(count);
        }
        if total == 0 || total > 256 {
            return None;
        }
        Some((pool.handle(), self.segments.clone()))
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
                    segs.extend_from_slice(&cur.segments);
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

/// Per-[`CounterType`] hardware-counter manager supporting ring-buffered
/// asynchronous batched draws with zero mid-frame GPU stalls.
///
/// Counters start lazily disabled (matching C# `Counters.cs`): zero hardware
/// query commands or GPU drain stalls are issued until a title actually calls
/// `reset_counter` / `report_counter` (or records an active transform-feedback draw).
pub struct VulkanCounters {
    device: Arc<VulkanDevice>,
    /// Lock-free fast-path flag: `false` until at least one counter is active.
    any_active: AtomicBool,
    /// Immutable occlusion `VkQueryPool` handle for lock-free shadow predicate binding.
    occlusion_pool_handle: vk::QueryPool,
    inner: Mutex<CountersInner>,
}

struct CountersInner {
    occlusion: RegularCounter,
    primitives: RegularCounter,
    transform_feedback: RegularCounter,
}

#[allow(clippy::struct_excessive_bools)]
struct RegularCounter {
    pool: Option<Arc<VulkanQueryPool>>,
    active: bool,
    precise: bool,
    indexed: bool,
    /// Next query slot to assign in `0..QUERY_POOL_SLOTS`.
    write_cursor: u32,
    /// Start slot of the current contiguous open span (`<= write_cursor`).
    span_start: u32,
    /// Submission ID of the most recent draw recorded into this counter.
    last_draw_sub_id: u64,
    /// Earlier wrapped segments belonging to the current unreported span.
    open_segments: Vec<(u32, u32)>,
    /// Pre-drained raw sum from open segments flushed before their ring chunk
    /// was reset (prevents `vkCmdResetQueryPool` from wiping unread open slots
    /// when a title records `>= QUERY_POOL_SLOTS` draws between reports).
    open_accumulated: u64,
    /// Monotonic reset counter so out-of-lock open-segment drains never apply
    /// after an intervening `reset()`.
    reset_epoch: u64,
    /// Whether each 4,096-slot chunk has already been reset for this pass.
    chunk_ready: [bool; QUERY_NUM_CHUNKS],
    /// Outstanding async spans referencing slots in this pool.
    pending_spans: VecDeque<Arc<AsyncCounterSpan>>,
    /// Most recently reported span in the current un-reset accumulation chain.
    last_span: Option<Arc<AsyncCounterSpan>>,
    /// Whether `reset()` cleared the accumulation chain before the next report.
    clear_pending: bool,
}

impl RegularCounter {
    /// Collect unresolved spans overlapping the chunk that `write_cursor` is
    /// about to enter (if that chunk is not yet reset).
    fn spans_blocking_next_chunk(&mut self) -> Vec<Arc<AsyncCounterSpan>> {
        if !self.active || self.pool.is_none() {
            return Vec::new();
        }
        let next_cursor = if self.write_cursor >= QUERY_POOL_SLOTS {
            0
        } else {
            self.write_cursor
        };
        let chunk = (next_cursor / QUERY_CHUNK_SLOTS) as usize;
        if self.chunk_ready[chunk] {
            return Vec::new();
        }
        let chunk_start = next_cursor - (next_cursor % QUERY_CHUNK_SLOTS);
        let chunk_end = chunk_start + QUERY_CHUNK_SLOTS;
        self.prune_resolved();
        self.pending_spans
            .iter()
            .filter(|s| !s.is_resolved() && s.touches_range(chunk_start, chunk_end))
            .cloned()
            .collect()
    }

    /// If the next un-reset chunk overlaps any unread open slots (`open_segments`
    /// or `span_start..write_cursor`), detach those segments so the caller can
    /// flush and sum them into `open_accumulated` BEFORE `vkCmdResetQueryPool`
    /// wipes the chunk.
    fn take_open_segments_blocking_next_chunk(&mut self) -> Option<OpenQueryDrain> {
        if !self.active {
            return None;
        }
        let pool = self.pool.as_ref()?;
        let next_cursor = if self.write_cursor >= QUERY_POOL_SLOTS {
            0
        } else {
            self.write_cursor
        };
        let chunk = (next_cursor / QUERY_CHUNK_SLOTS) as usize;
        if self.chunk_ready[chunk] {
            return None;
        }
        let chunk_start = next_cursor - (next_cursor % QUERY_CHUNK_SLOTS);
        let chunk_end = chunk_start + QUERY_CHUNK_SLOTS;
        let open_seg_overlaps = self.open_segments.iter().any(|&(start, count)| {
            count > 0 && start < chunk_end && start.saturating_add(count) > chunk_start
        });
        let active_span_overlaps = self.span_start < self.write_cursor
            && self.span_start < chunk_end
            && self.write_cursor > chunk_start;
        if !open_seg_overlaps && !active_span_overlaps {
            return None;
        }
        let mut segs = std::mem::take(&mut self.open_segments);
        if self.write_cursor > self.span_start {
            segs.push((self.span_start, self.write_cursor - self.span_start));
            self.span_start = self.write_cursor;
        }
        if segs.is_empty() {
            return None;
        }
        Some((
            Arc::clone(pool),
            segs,
            self.last_draw_sub_id,
            self.reset_epoch,
        ))
    }

    fn prune_resolved(&mut self) {
        while self.pending_spans.front().is_some_and(|s| s.is_resolved()) {
            self.pending_spans.pop_front();
        }
    }

    /// Non-blockingly resolve any front pending spans whose fences retired.
    fn try_resolve_pending(&mut self) {
        while let Some(front) = self.pending_spans.front() {
            if front.try_resolve().is_some() {
                self.pending_spans.pop_front();
            } else {
                break;
            }
        }
    }

    /// Reserve one query slot and an optional 4,096-slot chunk reset.
    fn take_slot(&mut self, sub_id: u64) -> TakeSlotResult {
        if !self.active {
            return (None, None, None);
        }
        let Some(pool) = self.pool.as_ref() else {
            return (None, None, None);
        };
        let prev_cursor = self.write_cursor;
        let prev_span_start = self.span_start;
        let mut pushed_open_segment = false;
        if self.write_cursor >= QUERY_POOL_SLOTS {
            if self.span_start < QUERY_POOL_SLOTS {
                self.open_segments
                    .push((self.span_start, QUERY_POOL_SLOTS - self.span_start));
                pushed_open_segment = true;
            }
            self.write_cursor = 0;
            self.span_start = 0;
        }
        let slot = self.write_cursor;
        let chunk = (slot / QUERY_CHUNK_SLOTS) as usize;
        let prev_chunk_ready = self.chunk_ready[chunk];
        let reset = if self.chunk_ready[chunk] {
            None
        } else {
            self.chunk_ready[chunk] = true;
            let chunk_start = slot - (slot % QUERY_CHUNK_SLOTS);
            Some((pool.handle(), chunk_start, QUERY_CHUNK_SLOTS))
        };
        self.write_cursor += 1;
        if self.write_cursor % QUERY_CHUNK_SLOTS == 0 {
            // Chunk is now full; next wrap back into this chunk must drain & reset it.
            self.chunk_ready[chunk] = false;
        }
        self.last_draw_sub_id = self.last_draw_sub_id.max(sub_id);
        let rb = QueryRollback {
            pool: pool.handle(),
            prev_cursor,
            prev_span_start,
            prev_chunk_idx: chunk,
            prev_chunk_ready,
            pushed_open_segment,
        };
        (
            reset,
            Some(DrawQuery {
                pool: pool.handle(),
                slot,
                precise: self.precise,
                indexed: self.indexed,
            }),
            Some(rb),
        )
    }

    /// Seal the current span into an [`AsyncCounterSpan`] without stalling GPU.
    fn report_async(&mut self, device: &Arc<VulkanDevice>, divisor: f64) -> Arc<AsyncCounterSpan> {
        let mut segments = std::mem::take(&mut self.open_segments);
        if self.write_cursor > self.span_start {
            segments.push((self.span_start, self.write_cursor - self.span_start));
        }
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

        let span = Arc::new(AsyncCounterSpan {
            device: Some(Arc::clone(device)),
            pool: self.pool.clone(),
            base_raw,
            segments,
            submission_id: self.last_draw_sub_id,
            prev: parking_lot::Mutex::new(prev),
            divisor,
            resolved: AtomicBool::new(false),
            value: AtomicU64::new(0),
            reduced_pred_slot: AtomicU32::new(0),
            resolve_lock: Mutex::new(()),
        });
        self.prune_resolved();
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
    /// Creates the counter manager, allocating 16,384-slot ring query pools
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
                span_start: 0,
                last_draw_sub_id: 0,
                open_segments: Vec::new(),
                open_accumulated: 0,
                reset_epoch: 0,
                chunk_ready: [false; QUERY_NUM_CHUNKS],
                pending_spans: VecDeque::new(),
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
        Ok(Self {
            device: Arc::clone(device),
            any_active: AtomicBool::new(false),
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

    /// Lock-free handle of the hardware occlusion query pool, if supported.
    #[must_use]
    pub const fn occlusion_pool_handle(&self) -> vk::QueryPool {
        self.occlusion_pool_handle
    }

    /// Reserve slots for one draw on the active batched command buffer.
    ///
    /// Lock-free zero-allocation fast path when no hardware counters have been
    /// activated and transform feedback is inactive.
    ///
    /// # Panics
    ///
    /// Panics if the counter lock is poisoned.
    #[must_use]
    pub fn begin_batched_draw(&self, tf_active: bool, sub_id: u64) -> BatchedDrawQueries {
        if !tf_active && !self.any_active.load(Ordering::Acquire) {
            return BatchedDrawQueries::default();
        }
        // Check if entering an un-reset chunk requires resolving ancient spans
        // or draining unread open segments overlapping that chunk BEFORE
        // `vkCmdResetQueryPool` wipes those slots.
        let (blocking_spans, open_occ, open_prim, open_tf) = {
            let mut inner = self.inner.lock().expect("counter lock");
            if tf_active
                && !inner.transform_feedback.active
                && inner.transform_feedback.pool.is_some()
            {
                inner.transform_feedback.active = true;
                self.any_active.store(true, Ordering::Release);
            }
            let mut spans = inner.occlusion.spans_blocking_next_chunk();
            spans.extend(inner.primitives.spans_blocking_next_chunk());
            if tf_active {
                spans.extend(inner.transform_feedback.spans_blocking_next_chunk());
            }
            let open_occ = inner.occlusion.take_open_segments_blocking_next_chunk();
            let open_prim = inner.primitives.take_open_segments_blocking_next_chunk();
            let open_tf = if tf_active {
                inner
                    .transform_feedback
                    .take_open_segments_blocking_next_chunk()
            } else {
                None
            };
            (spans, open_occ, open_prim, open_tf)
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
        let drain_open = |open: Option<OpenQueryDrain>| -> Option<(u64, u64)> {
            let (pool, segs, draw_sub_id, epoch) = open?;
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
            Some((sum, epoch))
        };
        let drained_occ = drain_open(open_occ);
        let drained_prim = drain_open(open_prim);
        let drained_tf = drain_open(open_tf);

        let fresh_sub_id = self.device.current_submission_id_fast().max(sub_id);
        let mut out = BatchedDrawQueries::default();
        let mut inner = self.inner.lock().expect("counter lock");
        if let Some((sum, epoch)) = drained_occ {
            if inner.occlusion.reset_epoch == epoch {
                inner.occlusion.open_accumulated =
                    inner.occlusion.open_accumulated.saturating_add(sum);
            }
        }
        if let Some((sum, epoch)) = drained_prim {
            if inner.primitives.reset_epoch == epoch {
                inner.primitives.open_accumulated =
                    inner.primitives.open_accumulated.saturating_add(sum);
            }
        }
        if let Some((sum, epoch)) = drained_tf {
            if inner.transform_feedback.reset_epoch == epoch {
                inner.transform_feedback.open_accumulated = inner
                    .transform_feedback
                    .open_accumulated
                    .saturating_add(sum);
            }
        }
        let (r0, q0, rb0) = inner.occlusion.take_slot(fresh_sub_id);
        if let Some(r) = r0 {
            out.push_reset(r);
        }
        if let Some(q) = q0 {
            out.push_query(q);
        }
        if let Some(rb) = rb0 {
            out.push_rollback(rb);
        }
        let (r1, q1, rb1) = inner.primitives.take_slot(fresh_sub_id);
        if let Some(r) = r1 {
            out.push_reset(r);
        }
        if let Some(q) = q1 {
            out.push_query(q);
        }
        if let Some(rb) = rb1 {
            out.push_rollback(rb);
        }
        if tf_active {
            let (r2, q2, rb2) = inner.transform_feedback.take_slot(fresh_sub_id);
            if let Some(r) = r2 {
                out.push_reset(r);
            }
            if let Some(q) = q2 {
                out.push_query(q);
            }
            if let Some(rb) = rb2 {
                out.push_rollback(rb);
            }
        }
        drop(inner);
        out
    }

    /// Roll back query slots reserved by [`Self::begin_batched_draw`] when the
    /// caller bails out before recording resets/begin/end into the command buffer.
    ///
    /// # Panics
    ///
    /// Panics if the counter lock is poisoned.
    pub fn cancel_batched_draw(&self, batched: &BatchedDrawQueries) {
        if batched.rollback_len == 0 {
            return;
        }
        let mut inner = self.inner.lock().expect("counter lock");
        let rollback = |counter: &mut RegularCounter| {
            let Some(pool) = counter.pool.as_ref() else {
                return;
            };
            let handle = pool.handle();
            for rb in &batched.rollbacks[..batched.rollback_len] {
                if rb.pool == handle {
                    counter.write_cursor = rb.prev_cursor;
                    counter.span_start = rb.prev_span_start;
                    if rb.prev_chunk_idx < QUERY_NUM_CHUNKS {
                        counter.chunk_ready[rb.prev_chunk_idx] = rb.prev_chunk_ready;
                    }
                    if rb.pushed_open_segment {
                        let _ = counter.open_segments.pop();
                    }
                }
            }
        };
        rollback(&mut inner.occlusion);
        rollback(&mut inner.primitives);
        rollback(&mut inner.transform_feedback);
    }

    /// Update `last_draw_sub_id` when a command-buffer rollover between
    /// `begin_batched_draw` and draw recording placed the draw in a newer
    /// submission than originally snapshotted.
    ///
    /// # Panics
    ///
    /// Panics if the counter lock is poisoned.
    pub fn note_actual_sub_id(&self, sub_id: u64) {
        let mut inner = self.inner.lock().expect("counter lock");
        if inner.occlusion.active {
            inner.occlusion.last_draw_sub_id = inner.occlusion.last_draw_sub_id.max(sub_id);
        }
        if inner.primitives.active {
            inner.primitives.last_draw_sub_id = inner.primitives.last_draw_sub_id.max(sub_id);
        }
        if inner.transform_feedback.active {
            inner.transform_feedback.last_draw_sub_id =
                inner.transform_feedback.last_draw_sub_id.max(sub_id);
        }
    }

    /// Seal the current counter span for `counter_type` into an asynchronous
    /// [`AsyncCounterSpan`] with zero mid-frame GPU stalls.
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
        let target = match counter_type {
            CounterType::SamplesPassed => &mut inner.occlusion,
            CounterType::PrimitivesGenerated => &mut inner.primitives,
            CounterType::TransformFeedbackPrimitivesWritten => &mut inner.transform_feedback,
        };
        if !target.active && target.pool.is_some() {
            target.active = true;
            self.any_active.store(true, Ordering::Release);
        }
        target.report_async(&self.device, divisor)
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
        if !self.any_active.load(Ordering::Acquire) {
            return;
        }
        let _ = self.device.reclaim_nonblocking();
        let mut inner = self.inner.lock().expect("counter lock");
        inner.occlusion.try_resolve_pending();
        inner.primitives.try_resolve_pending();
        inner.transform_feedback.try_resolve_pending();
    }

    /// Discards the current span and zeroes the running total at the next report
    /// for `counter_type`.
    ///
    /// # Panics
    ///
    /// Panics if the counter lock is poisoned.
    pub fn reset(&self, counter_type: CounterType) {
        let mut inner = self.inner.lock().expect("counter lock");
        let target = match counter_type {
            CounterType::SamplesPassed => &mut inner.occlusion,
            CounterType::PrimitivesGenerated => &mut inner.primitives,
            CounterType::TransformFeedbackPrimitivesWritten => &mut inner.transform_feedback,
        };
        target.reset();
        let has_pool = target.pool.is_some();
        if has_pool {
            target.active = true;
        }
        drop(inner);
        if has_pool {
            self.any_active.store(true, Ordering::Release);
        }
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
        // Record > QUERY_POOL_SLOTS (16,384) consecutive draws without an
        // intervening `report()` so the ring wraps back into chunk 0.
        // Without draining open segments before `vkCmdResetQueryPool`,
        // `report()` would wait on reset-but-unwritten slots and trigger a
        // 3-second driver timeout -> VK_ERROR_DEVICE_LOST on Intel Iris Xe.
        let total_draws = super::QUERY_POOL_SLOTS + 128;
        for draw_idx in 0..total_draws {
            let sub_id = device.current_submission_id_fast();
            let batched = counters.begin_batched_draw(false, sub_id);
            let mut rec = device.recorder();
            let (_, cmd) = rec.ensure_recording(&device).expect("ensure recording");
            for &(pool, first, count) in batched.resets() {
                // SAFETY: `cmd` is recording outside a render pass.
                unsafe { dev.cmd_reset_query_pool(cmd, pool, first, count) };
            }
            for q in batched.queries() {
                // SAFETY: `cmd` is recording; slot was reset above.
                unsafe {
                    dev.cmd_begin_query(cmd, q.pool, q.slot, vk::QueryControlFlags::empty());
                    dev.cmd_end_query(cmd, q.pool, q.slot);
                }
            }
            let actual_sub_id = rec.current_submission_id();
            counters.note_actual_sub_id(actual_sub_id);
            if draw_idx % 256 == 255 {
                rec.flush(&device).expect("flush batch");
            }
        }

        // Also verify `cancel_batched_draw` cleanly rolls back a slot reservation
        // without leaving unwritten slots in the open span.
        let cancelled = counters.begin_batched_draw(false, device.current_submission_id_fast());
        counters.cancel_batched_draw(&cancelled);

        assert_eq!(
            counters.report(CounterType::SamplesPassed, 1.0),
            0,
            "wrapped 16,512-draw span must drain and resolve cleanly without device lost"
        );
        // Confirm the Vulkan device is still 100% healthy.
        device.flush_and_wait().expect("device must stay healthy");
    }

    #[test]
    fn deep_counter_span_chain_resolves_and_drops_without_stack_overflow() {
        use super::AsyncCounterSpan;
        use std::sync::Mutex;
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
                            device: None,
                            pool: None,
                            base_raw: 1,
                            segments: Vec::new(),
                            submission_id: 0,
                            prev: parking_lot::Mutex::new(cur),
                            divisor: 1.0,
                            resolved: AtomicBool::new(false),
                            value: AtomicU64::new(0),
                            reduced_pred_slot: AtomicU32::new(0),
                            resolve_lock: Mutex::new(()),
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
}
