// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! Vulkan hardware counter query pools with batched multi-slot recording.
//!
//! Each supported `CounterType` owns a multi-slot `VkQueryPool` (64 slots).
//! Instead of resetting and stalling after every single draw, consecutive draws
//! record into successive slots inside the active batched command buffer, and
//! `report()` (or pool wraparound) flushes the GPU once and folds all recorded
//! slots via `vkGetQueryPoolResults`.

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};

use ash::vk;
use ryujinx_graphics_gal::CounterType;

use crate::VulkanError;
use crate::device::VulkanDevice;

/// Number of query slots allocated per counter type so draws can batch without
/// stalling on every draw.
const QUERY_POOL_SLOTS: u32 = 4096;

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

    /// Reads and sums 64-bit results for slots `0..used_count`.
    fn sum_results(&self, used_count: u32) -> Result<u64, VulkanError> {
        if used_count == 0 {
            return Ok(0);
        }
        let flags = vk::QueryResultFlags::TYPE_64 | vk::QueryResultFlags::WAIT;
        if self.query_type == vk::QueryType::TRANSFORM_FEEDBACK_STREAM_EXT {
            let mut data = vec![[0u64; 2]; used_count as usize];
            // SAFETY: `0..used_count` is within the pool; each slot is 16 bytes.
            unsafe {
                self.device
                    .device()
                    .get_query_pool_results(self.pool, 0, &mut data, flags)
            }?;
            let idx = self.tf_result_index.min(1);
            return Ok(data
                .into_iter()
                .fold(0u64, |acc, pair| acc.saturating_add(pair[idx])));
        }
        if self.query_type == vk::QueryType::PIPELINE_STATISTICS
            && self.pipeline_statistics.as_raw().count_ones() == 2
        {
            let mut data = vec![[0u64; 2]; used_count as usize];
            // SAFETY: `0..used_count` is within the pool; each slot is 16 bytes.
            unsafe {
                self.device
                    .device()
                    .get_query_pool_results(self.pool, 0, &mut data, flags)
            }?;
            return Ok(data.into_iter().fold(0u64, |acc, pair| {
                acc.saturating_add(if pair[1] > 0 { pair[1] } else { pair[0] })
            }));
        }
        let mut data = vec![0u64; used_count as usize];
        // SAFETY: `0..used_count` is within the pool and submitted before waiting.
        unsafe {
            self.device
                .device()
                .get_query_pool_results(self.pool, 0, &mut data, flags)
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
#[derive(Clone, Copy)]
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

/// Adds `count` scaled by `divisor` into `accumulated` (`ceil(count / divisor)`).
fn accumulate(accumulated: u64, count: u64, divisor: f64) -> u64 {
    let count_f: f64 = num_traits::cast(count).unwrap_or(f64::INFINITY);
    let scaled = (count_f / divisor).ceil();
    let add: u64 = num_traits::cast(scaled).unwrap_or(count);
    accumulated.saturating_add(add)
}

/// Per-[`CounterType`] hardware-counter manager supporting batched draws across
/// multi-slot query pools.
///
/// Counters start lazily disabled (matching C# `Counters.cs`): zero hardware
/// query commands or GPU drain stalls are issued until a title actually calls
/// `reset_counter` / `report_counter` (or records an active transform-feedback draw).
pub struct VulkanCounters {
    device: Arc<VulkanDevice>,
    /// Lock-free fast-path flag: `false` until at least one counter is active.
    any_active: AtomicBool,
    inner: Mutex<CountersInner>,
}

struct CountersInner {
    occlusion: RegularCounter,
    primitives: RegularCounter,
    transform_feedback: RegularCounter,
}

#[allow(clippy::struct_excessive_bools)]
struct RegularCounter {
    pool: Option<VulkanQueryPool>,
    active: bool,
    precise: bool,
    indexed: bool,
    /// Number of slots recorded since the last drain/reset (`0..=QUERY_POOL_SLOTS`).
    used_slots: u32,
    /// Whether the pool needs a `vkCmdResetQueryPool(0..QUERY_POOL_SLOTS)` outside
    /// a render pass before the next slot is recorded.
    needs_reset: bool,
    span: u64,
    accumulated: u64,
    clear_pending: bool,
}

impl RegularCounter {
    const fn is_full(&self) -> bool {
        self.active && self.pool.is_some() && self.used_slots >= QUERY_POOL_SLOTS
    }

    fn pending_reset(&self) -> Option<(vk::QueryPool, u32)> {
        if self.active && self.needs_reset {
            self.pool.as_ref().map(|p| (p.handle(), p.count()))
        } else {
            None
        }
    }

    fn take_slot(&mut self) -> Option<DrawQuery> {
        if !self.active {
            return None;
        }
        let pool = self.pool.as_ref()?;
        let slot = self.used_slots;
        self.used_slots += 1;
        self.needs_reset = false;
        Some(DrawQuery {
            pool: pool.handle(),
            slot,
            precise: self.precise,
            indexed: self.indexed,
        })
    }

    fn fold_used_slots(&mut self) -> Result<(), VulkanError> {
        if self.used_slots == 0 {
            return Ok(());
        }
        if let Some(pool) = &self.pool {
            let sum = pool.sum_results(self.used_slots)?;
            self.span = self.span.saturating_add(sum);
        }
        self.used_slots = 0;
        self.needs_reset = true;
        Ok(())
    }

    fn report(&mut self, divisor: f64) -> u64 {
        if self.clear_pending {
            self.accumulated = 0;
            self.clear_pending = false;
        }
        let span = std::mem::take(&mut self.span);
        self.accumulated = accumulate(self.accumulated, span, divisor);
        self.accumulated
    }

    const fn reset(&mut self) {
        self.span = 0;
        self.used_slots = 0;
        self.needs_reset = true;
        self.clear_pending = true;
    }
}

impl VulkanCounters {
    /// Creates the counter manager, allocating 64-slot query pools for each
    /// device-supported counter type.
    ///
    /// # Errors
    ///
    /// Returns [`VulkanError`] if a query pool cannot be created.
    pub fn new(device: &Arc<VulkanDevice>) -> Result<Self, VulkanError> {
        let make_pool =
            |counter_type: CounterType| -> Result<Option<VulkanQueryPool>, VulkanError> {
                if counter_type_supported(device, counter_type) {
                    let (query_type, stats) = query_type_for(counter_type);
                    Ok(Some(VulkanQueryPool::new(
                        Arc::clone(device),
                        query_type,
                        QUERY_POOL_SLOTS,
                        stats,
                    )?))
                } else {
                    Ok(None)
                }
            };
        let new_counter = |pool: Option<VulkanQueryPool>, precise: bool, indexed: bool| {
            let has_pool = pool.is_some();
            RegularCounter {
                pool,
                active: false,
                precise,
                indexed,
                used_slots: 0,
                needs_reset: has_pool,
                span: 0,
                accumulated: 0,
                clear_pending: false,
            }
        };
        // Prefer `TRANSFORM_FEEDBACK_STREAM_EXT` index 1 (`primitives_generated`)
        // for `PrimitivesGenerated` when supported so both VS-only and GS draws
        // report exact hardware primitive counts; otherwise fall back to dual
        // `INPUT_ASSEMBLY_PRIMITIVES | GEOMETRY_SHADER_PRIMITIVES` pipeline stats.
        let (prims_pool, prims_indexed) = if device.transform_feedback_queries_supported() {
            (
                Some(VulkanQueryPool::new_with_tf_index(
                    Arc::clone(device),
                    vk::QueryType::TRANSFORM_FEEDBACK_STREAM_EXT,
                    QUERY_POOL_SLOTS,
                    vk::QueryPipelineStatisticFlags::empty(),
                    1,
                )?),
                true,
            )
        } else {
            (make_pool(CounterType::PrimitivesGenerated)?, false)
        };
        Ok(Self {
            device: Arc::clone(device),
            any_active: AtomicBool::new(false),
            inner: Mutex::new(CountersInner {
                occlusion: new_counter(
                    make_pool(CounterType::SamplesPassed)?,
                    device.occlusion_query_precise_supported(),
                    false,
                ),
                primitives: new_counter(prims_pool, false, prims_indexed),
                transform_feedback: new_counter(
                    make_pool(CounterType::TransformFeedbackPrimitivesWritten)?,
                    false,
                    true,
                ),
            }),
        })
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
    pub fn begin_batched_draw(
        &self,
        tf_active: bool,
    ) -> (Vec<(vk::QueryPool, u32)>, Vec<DrawQuery>) {
        if !tf_active && !self.any_active.load(Ordering::Acquire) {
            return (Vec::new(), Vec::new());
        }
        let needs_drain = {
            let mut inner = self.inner.lock().expect("counter lock");
            if tf_active
                && !inner.transform_feedback.active
                && inner.transform_feedback.pool.is_some()
            {
                inner.transform_feedback.active = true;
                self.any_active.store(true, Ordering::Release);
            }
            inner.occlusion.is_full()
                || inner.primitives.is_full()
                || (tf_active && inner.transform_feedback.is_full())
        };
        if needs_drain {
            let _ = self.device.flush_and_wait();
            let mut inner = self.inner.lock().expect("counter lock");
            let _ = inner.occlusion.fold_used_slots();
            let _ = inner.primitives.fold_used_slots();
            let _ = inner.transform_feedback.fold_used_slots();
        }
        let mut inner = self.inner.lock().expect("counter lock");
        let resets: Vec<(vk::QueryPool, u32)> = [
            inner.occlusion.pending_reset(),
            inner.primitives.pending_reset(),
            if tf_active {
                inner.transform_feedback.pending_reset()
            } else {
                None
            },
        ]
        .into_iter()
        .flatten()
        .collect();
        let queries: Vec<DrawQuery> = [
            inner.occlusion.take_slot(),
            inner.primitives.take_slot(),
            if tf_active {
                inner.transform_feedback.take_slot()
            } else {
                None
            },
        ]
        .into_iter()
        .flatten()
        .collect();
        drop(inner);
        (resets, queries)
    }

    /// Roll back query slots reserved by [`Self::begin_batched_draw`] when the
    /// caller bails out before recording resets/begin/end into the command buffer.
    ///
    /// # Panics
    ///
    /// Panics if the counter lock is poisoned.
    pub fn cancel_batched_draw(&self, resets: &[(vk::QueryPool, u32)], queries: &[DrawQuery]) {
        let mut inner = self.inner.lock().expect("counter lock");
        let rollback = |counter: &mut RegularCounter| {
            let Some(pool) = counter.pool.as_ref() else {
                return;
            };
            let handle = pool.handle();
            if queries.iter().any(|q| q.pool == handle) {
                counter.used_slots = counter.used_slots.saturating_sub(1);
            }
            if resets.iter().any(|&(p, _)| p == handle) {
                counter.needs_reset = true;
            }
        };
        rollback(&mut inner.occlusion);
        rollback(&mut inner.primitives);
        rollback(&mut inner.transform_feedback);
    }

    /// Flush all pending GPU work, fold any recorded query slots into the
    /// current span, and return the divisor-scaled running total.
    ///
    /// # Panics
    ///
    /// Panics if the counter lock is poisoned.
    #[must_use]
    pub fn report(&self, counter_type: CounterType, divisor: f64) -> u64 {
        let has_used = {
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
            inner.occlusion.used_slots > 0
                || inner.primitives.used_slots > 0
                || inner.transform_feedback.used_slots > 0
        };
        if has_used {
            let _ = self.device.flush_and_wait();
            let mut inner = self.inner.lock().expect("counter lock");
            let _ = inner.occlusion.fold_used_slots();
            let _ = inner.primitives.fold_used_slots();
            let _ = inner.transform_feedback.fold_used_slots();
        }
        let mut inner = self.inner.lock().expect("counter lock");
        match counter_type {
            CounterType::SamplesPassed => inner.occlusion.report(divisor),
            CounterType::PrimitivesGenerated => inner.primitives.report(divisor),
            CounterType::TransformFeedbackPrimitivesWritten => {
                inner.transform_feedback.report(divisor)
            }
        }
    }

    /// Discards the current span and zeroes the running total at the next report
    /// for `counter_type`.
    ///
    /// # Panics
    ///
    /// Panics if the counter lock is poisoned.
    pub fn reset(&self, counter_type: CounterType) {
        // Discarding a counter span does not need a synchronous CPU-GPU stall:
        // resetting `used_slots = 0` and setting `needs_reset = true` schedules
        // an asynchronous `vkCmdResetQueryPool` outside the next render pass.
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
}
