// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! GL hardware counter queries.
//!
//! Ports the result-reading core of C#
//! `Ryujinx.Graphics.OpenGL.Queries.BufferedQuery`.
//!
//! The C# original reads query results asynchronously on a dedicated per-type
//! consumer thread, through a persistent-mapped query buffer. Our GL backend
//! runs on a single surfaceless context that is current on exactly one thread
//! (all GL access is serialised onto the render thread by the multithreading
//! `ThreadedRenderer` command queue), so there is no second thread to read
//! results on and no need for the cross-thread mapped buffer. Instead we read
//! results directly on the render thread with `glGetQueryObject`: a
//! non-blocking availability poll ([`BufferedQuery::try_get_result`]) and a
//! blocking await ([`BufferedQuery::await_result`]). These return the exact same
//! values the C# path produces -- they are the single-context equivalent of the
//! C# consumer thread, without its concurrency surface.
//!
//! [`Counters`] collapses C# `Queries.Counters` + `CounterQueue` into one
//! render-thread manager: one running query per [`CounterType`] accumulates
//! samples, [`Counters::report`] ends the running span and starts a new one,
//! [`Counters::update`] resolves finished spans non-blocking, and
//! [`GlCounterEvent::flush`] resolves a specific span blocking. The accumulation
//! and clear semantics mirror C# `CounterQueue`/`CounterQueueEvent`.
//!
//! A [`GlCounterEvent`] holds **no** GL object -- only a shared, resolvable
//! result slot. The manager owns every [`BufferedQuery`], so a query is only
//! ever deleted on the render thread (in [`Counters::update`]/`flush`, or when
//! the renderer drops), even though the last event handle may be dropped on the
//! GPU thread (the GAL counter cache lives there). This is what makes the event
//! safely `Send + Sync` over a thread-affine GL context.

use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Weak};

use parking_lot::Mutex;
use ryujinx_graphics_gal::{CounterEvent, CounterType};

/// A single GL query object recording one occlusion / primitive counter.
///
/// Wraps a `glGenQueries` name bound to a fixed target (e.g.
/// `GL_SAMPLES_PASSED`). Recording is bracketed by [`begin`](Self::begin) /
/// [`end`](Self::end); the result is read once the query has ended.
pub struct BufferedQuery {
    /// The GL query object name.
    query: u32,
    /// The GL query target this object records (e.g. `GL_SAMPLES_PASSED`).
    target: u32,
    /// Whether recording is currently in progress (between `begin` and `end`).
    active: bool,
}

impl BufferedQuery {
    /// Creates a query object for `target` (a `GL_*` query target enum).
    #[must_use]
    pub fn new(target: u32) -> Self {
        let mut query = 0u32;
        // SAFETY: a GL context is current; `query` receives one query name.
        unsafe {
            gl::GenQueries(1, &raw mut query);
        }
        Self {
            query,
            target,
            active: false,
        }
    }

    /// The underlying GL query object name (for host conditional rendering).
    #[must_use]
    pub const fn query(&self) -> u32 {
        self.query
    }

    /// Whether the target this query records (a `GL_*` query target enum).
    #[must_use]
    pub const fn target(&self) -> u32 {
        self.target
    }

    /// Starts recording the counter.
    pub fn begin(&mut self) {
        // SAFETY: a GL context is current; `query` is a live query name and no
        // query of this target is currently active.
        unsafe {
            gl::BeginQuery(self.target, self.query);
        }
        self.active = true;
    }

    /// Discards the in-progress recording and starts a fresh one on the same
    /// object. Mirrors C# `BufferedQuery.Reset`.
    pub fn reset(&mut self) {
        // SAFETY: a GL context is current; `query` is a live query name. We end
        // the active recording (if any) before restarting so the target never
        // has two concurrent queries.
        unsafe {
            if self.active {
                gl::EndQuery(self.target);
            }
            gl::BeginQuery(self.target, self.query);
        }
        self.active = true;
    }

    /// Stops recording the counter; the result becomes readable.
    pub fn end(&mut self) {
        // SAFETY: a GL context is current; a query of this target is active.
        unsafe {
            gl::EndQuery(self.target);
        }
        self.active = false;
    }

    /// Returns the counter result if it is already available, without blocking.
    ///
    /// Returns `None` while the GPU is still producing the result. Must only be
    /// called after [`end`](Self::end): querying the result (or its
    /// availability) of a still-recording query is a GL error.
    #[must_use]
    pub fn try_get_result(&self) -> Option<u64> {
        let mut available: i32 = 0;
        // SAFETY: a GL context is current; `query` is a live query name.
        unsafe {
            gl::GetQueryObjectiv(self.query, gl::QUERY_RESULT_AVAILABLE, &raw mut available);
        }
        if available == 0 {
            None
        } else {
            Some(self.read_result())
        }
    }

    /// Returns the counter result, blocking until the GPU has produced it.
    ///
    /// Must only be called after [`end`](Self::end); `glGetQueryObject` with
    /// `GL_QUERY_RESULT` blocks until the value is ready.
    #[must_use]
    pub fn await_result(&self) -> u64 {
        self.read_result()
    }

    /// Reads `GL_QUERY_RESULT` as a 64-bit unsigned value.
    fn read_result(&self) -> u64 {
        let mut result: u64 = 0;
        // SAFETY: a GL context is current; `query` is a live query name that has
        // been ended, so a result is (or will become) available.
        unsafe {
            gl::GetQueryObjectui64v(self.query, gl::QUERY_RESULT, &raw mut result);
        }
        result
    }
}

impl Drop for BufferedQuery {
    fn drop(&mut self) {
        // SAFETY: a GL context is current; deleting a live query name (deleting
        // an active query implicitly ends it).
        unsafe {
            gl::DeleteQueries(1, &raw const self.query);
        }
    }
}

/// Number of GAL [`CounterType`] variants (one query queue per type).
const COUNTER_TYPE_COUNT: usize = 3;

/// The GL query target recording `counter_type`. Mirrors C# `CounterQueue.GetTarget`.
const fn gl_target(counter_type: CounterType) -> u32 {
    match counter_type {
        CounterType::SamplesPassed => gl::SAMPLES_PASSED,
        CounterType::PrimitivesGenerated => gl::PRIMITIVES_GENERATED,
        CounterType::TransformFeedbackPrimitivesWritten => {
            gl::TRANSFORM_FEEDBACK_PRIMITIVES_WRITTEN
        }
    }
}

/// Adds `count` scaled by `divisor` into `accumulated`, mirroring C#
/// `CounterQueueEvent.TryConsume`: `result += ceil(count / divisor)`.
///
/// C# special-cases `divisor == 1` to add `count` directly; `ceil(count / 1.0)`
/// is identical, so the single ceil-division subsumes both. Uses checked numeric
/// conversions (no lossy `as` casts) and saturates on the implausible overflow.
fn accumulate(accumulated: u64, count: u64, divisor: f64) -> u64 {
    let count_f: f64 = num_traits::cast(count).unwrap_or(f64::INFINITY);
    let scaled = (count_f / divisor).ceil();
    let add: u64 = num_traits::cast(scaled).unwrap_or(count);
    accumulated.saturating_add(add)
}

/// The shared, resolvable state behind a [`GlCounterEvent`].
struct CounterEventInner {
    /// Set when the counter's memory region is unmapped; gates the write-back.
    invalid: AtomicBool,
    /// The resolved accumulated counter value, once the query has completed.
    result: Mutex<Option<u64>>,
    /// Back-reference to this event's queue, so [`GlCounterEvent::flush`] can
    /// force its span to resolve. `Weak` so events never keep the queue (and its
    /// GL query objects) alive past the renderer.
    queue: Weak<Mutex<CounterQueue>>,
}

/// A GL performance-counter event handle.
///
/// Cheap to clone (shares its internal counter state); holds no GL object. The
/// resolved value is read with [`result`](Self::result) once available.
#[derive(Clone)]
pub struct GlCounterEvent {
    inner: Arc<CounterEventInner>,
}

impl GlCounterEvent {
    /// Creates a fresh, unresolved event bound to `queue`.
    fn new(queue: &Arc<Mutex<CounterQueue>>) -> Self {
        Self {
            inner: Arc::new(CounterEventInner {
                invalid: AtomicBool::new(false),
                result: Mutex::new(None),
                queue: Arc::downgrade(queue),
            }),
        }
    }

    /// The resolved accumulated counter value, or `None` while the span is still
    /// in flight. Call [`Counters::update`] (or [`flush`](CounterEvent::flush))
    /// to drive resolution.
    #[must_use]
    pub fn result(&self) -> Option<u64> {
        *self.inner.result.lock()
    }

    /// Records the resolved accumulated value.
    fn set_result(&self, value: u64) {
        *self.inner.result.lock() = Some(value);
    }
}

impl CounterEvent for GlCounterEvent {
    fn invalid(&self) -> bool {
        self.inner.invalid.load(Ordering::Acquire)
    }

    fn set_invalid(&self, value: bool) {
        self.inner.invalid.store(value, Ordering::Release);
    }

    fn reserve_for_host_access(&self) -> bool {
        // A value that is already available cannot be reserved (it may be
        // consumed at any time); otherwise the shared `Arc` keeps the pending
        // event alive for the host, so the reservation succeeds. Mirrors the
        // observable result of C# `ReserveForHostAccess` (its explicit refcount
        // is the GC/`Arc` lifetime here).
        self.inner.result.lock().is_none()
    }

    fn flush(&self) {
        if self.inner.result.lock().is_some() {
            return;
        }
        if let Some(queue) = self.inner.queue.upgrade() {
            queue.lock().flush_to(&self.inner);
        }
    }

    fn poll_result(&self) -> Option<u64> {
        self.result()
    }
}

/// One finished span awaiting its GL result.
struct PendingQuery {
    /// The ended query object (owned here so it is deleted on the render thread).
    query: BufferedQuery,
    /// The event whose result slot this span fills when it resolves.
    event: GlCounterEvent,
    /// The divisor to scale this span's raw count by.
    divisor: f64,
    /// Whether this span resets the running accumulator before adding (a guest
    /// `QueueReset` happened during it). Mirrors C# `ClearCounter`.
    clear: bool,
}

/// Per-[`CounterType`] query state: one running span, a FIFO of finished spans
/// awaiting resolution, and the running accumulated total.
struct CounterQueue {
    /// The GL query target for this type.
    target: u32,
    /// The query currently recording (the running span).
    current: BufferedQuery,
    /// Whether the running span has been `QueueReset` (clears on resolution).
    current_clear: bool,
    /// Finished spans, oldest first; resolved in order so the accumulator stays
    /// monotonic.
    pending: VecDeque<PendingQuery>,
    /// The running accumulated counter value for this type.
    accumulated: u64,
}

impl CounterQueue {
    /// Creates the queue and starts its first running span.
    fn new(target: u32) -> Self {
        let mut current = BufferedQuery::new(target);
        current.begin();
        Self {
            target,
            current,
            current_clear: false,
            pending: VecDeque::new(),
            accumulated: 0,
        }
    }

    /// Ends the running span (queuing it under `event`) and starts a new one.
    /// Mirrors C# `CounterQueue.QueueReport`.
    fn report(&mut self, event: GlCounterEvent, divisor: f64) {
        self.current.end();
        let clear = std::mem::take(&mut self.current_clear);

        let mut new_current = BufferedQuery::new(self.target);
        new_current.begin();
        let finished = std::mem::replace(&mut self.current, new_current);

        self.pending.push_back(PendingQuery {
            query: finished,
            event,
            divisor,
            clear,
        });
    }

    /// Discards the running span's recording and marks it to reset the
    /// accumulator on resolution. Mirrors C# `CounterQueue.QueueReset` /
    /// `CounterQueueEvent.Clear`.
    fn reset(&mut self) {
        self.current.reset();
        self.current_clear = true;
    }

    /// Resolves finished spans whose results are ready, oldest first, stopping
    /// at the first span still in flight. Mirrors C# `CounterQueue.Flush(false)`.
    fn poll_resolve(&mut self) {
        while let Some(front) = self.pending.front() {
            let Some(count) = front.query.try_get_result() else {
                break;
            };
            let p = self.pending.pop_front().expect("front was present");
            self.consume(&p, count);
        }
    }

    /// Blocks until the span owning `target` has resolved, resolving every span
    /// ahead of it in order. Mirrors C# `CounterQueue.FlushTo`.
    fn flush_to(&mut self, target: &Arc<CounterEventInner>) {
        while let Some(front) = self.pending.front() {
            let is_target = Arc::ptr_eq(&front.event.inner, target);
            let count = front.query.await_result();
            let p = self.pending.pop_front().expect("front was present");
            self.consume(&p, count);
            if is_target {
                return;
            }
        }
    }

    /// Folds a resolved span's `count` into the accumulator and publishes the
    /// result to its event. Mirrors C# `CounterQueueEvent.TryConsume`.
    fn consume(&mut self, p: &PendingQuery, count: u64) {
        if p.clear {
            self.accumulated = 0;
        }
        self.accumulated = accumulate(self.accumulated, count, p.divisor);
        p.event.set_result(self.accumulated);
    }
}

/// Per-[`CounterType`] GL query manager (one queue per type).
///
/// Owns every GL query object; all methods run on the render thread (the GAL
/// `Renderer` counter hooks are dispatched there by `ThreadedRenderer`).
pub struct Counters {
    queues: [Arc<Mutex<CounterQueue>>; COUNTER_TYPE_COUNT],
}

impl Counters {
    /// Creates the manager and starts a running span for every counter type.
    ///
    /// Requires a current GL context (it allocates query objects).
    #[must_use]
    pub fn new() -> Self {
        Self {
            queues: [
                Arc::new(Mutex::new(CounterQueue::new(gl_target(
                    CounterType::SamplesPassed,
                )))),
                Arc::new(Mutex::new(CounterQueue::new(gl_target(
                    CounterType::PrimitivesGenerated,
                )))),
                Arc::new(Mutex::new(CounterQueue::new(gl_target(
                    CounterType::TransformFeedbackPrimitivesWritten,
                )))),
            ],
        }
    }

    /// Ends the running span for `counter_type` and returns its event (whose
    /// result resolves once the GPU finishes the span). `divisor` scales the
    /// raw count; `host_reserved` requests a host-access reservation.
    #[must_use]
    pub fn report(
        &self,
        counter_type: CounterType,
        divisor: f64,
        host_reserved: bool,
    ) -> GlCounterEvent {
        let queue = &self.queues[counter_type as usize];
        let event = GlCounterEvent::new(queue);
        if host_reserved {
            let _ = event.reserve_for_host_access();
        }
        queue.lock().report(event.clone(), divisor);
        event
    }

    /// Resolves any finished spans across all counter types, non-blocking.
    /// Mirrors C# `Counters.Update`.
    pub fn update(&self) {
        for queue in &self.queues {
            queue.lock().poll_resolve();
        }
    }

    /// Discards and resets the running span for `counter_type`.
    /// Mirrors C# `Counters.QueueReset`.
    pub fn reset(&self, counter_type: CounterType) {
        self.queues[counter_type as usize].lock().reset();
    }
}

impl Default for Counters {
    /// Equivalent to [`Counters::new`]. Requires a current GL context (it
    /// allocates query objects).
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use super::BufferedQuery;
    use crate::context::GlContext;

    /// Asserts the GL error queue is clear, surfacing any error by name.
    fn assert_no_gl_error(stage: &str) {
        // SAFETY: a GL context is current.
        let err = unsafe { gl::GetError() };
        assert_eq!(err, gl::NO_ERROR, "GL error 0x{err:04x} after {stage}");
    }

    #[test]
    fn create_and_drop_emits_no_gl_error() {
        let Ok(_ctx) = GlContext::new() else {
            eprintln!("skipping: headless GL unavailable");
            return;
        };
        let query = BufferedQuery::new(gl::SAMPLES_PASSED);
        assert_ne!(query.query(), 0, "glGenQueries returned a non-zero name");
        assert_eq!(query.target(), gl::SAMPLES_PASSED);
        drop(query);
        assert_no_gl_error("create/drop of a SAMPLES_PASSED query");
    }

    #[test]
    fn samples_passed_with_no_draw_reads_back_zero() {
        let Ok(_ctx) = GlContext::new() else {
            eprintln!("skipping: headless GL unavailable");
            return;
        };
        let mut query = BufferedQuery::new(gl::SAMPLES_PASSED);

        // No draws are issued between begin and end, so zero samples pass.
        query.begin();
        query.end();

        // Force completion, then the non-blocking poll must observe the value.
        // SAFETY: a GL context is current.
        unsafe { gl::Finish() };
        assert_eq!(
            query.try_get_result(),
            Some(0),
            "non-blocking poll returns 0 samples after completion"
        );

        // The blocking await returns the same value.
        assert_eq!(query.await_result(), 0, "blocking await returns 0 samples");
        assert_no_gl_error("a no-draw SAMPLES_PASSED query lifecycle");
    }

    #[test]
    fn reset_restarts_recording_without_error() {
        let Ok(_ctx) = GlContext::new() else {
            eprintln!("skipping: headless GL unavailable");
            return;
        };
        let mut query = BufferedQuery::new(gl::PRIMITIVES_GENERATED);
        query.begin();
        // Discard the in-progress recording and start over.
        query.reset();
        query.end();
        // SAFETY: a GL context is current.
        unsafe { gl::Finish() };
        assert_eq!(
            query.await_result(),
            0,
            "no primitives generated after a reset with no draw"
        );
        assert_no_gl_error("a PRIMITIVES_GENERATED reset lifecycle");
    }

    // -- Counters manager --

    use super::{Counters, accumulate};
    use ryujinx_graphics_gal::{CounterEvent, CounterType};

    #[test]
    fn accumulate_matches_ceil_division() {
        // divisor == 1: adds the raw count.
        assert_eq!(accumulate(0, 100, 1.0), 100);
        assert_eq!(accumulate(100, 50, 1.0), 150);
        // divisor == scale^2 == 4: ceil(count / 4).
        assert_eq!(accumulate(0, 100, 4.0), 25);
        assert_eq!(accumulate(0, 101, 4.0), 26, "ceil rounds up the remainder");
        assert_eq!(accumulate(10, 7, 2.0), 14, "10 + ceil(7/2)=4");
    }

    #[test]
    fn report_resolves_to_zero_on_update_with_no_draws() {
        let Ok(_ctx) = GlContext::new() else {
            eprintln!("skipping: headless GL unavailable");
            return;
        };
        let counters = Counters::new();
        // End the running span; no draws happened, so it counts 0.
        let evt = counters.report(CounterType::SamplesPassed, 1.0, false);
        assert_eq!(
            evt.result(),
            None,
            "result is pending until update resolves it"
        );

        // SAFETY: a GL context is current; force the query to complete.
        unsafe { gl::Finish() };
        counters.update();
        assert_eq!(
            evt.result(),
            Some(0),
            "no-draw occlusion span resolves to 0"
        );
        // The GAL trait poll channel reports the same resolved value.
        assert_eq!(
            CounterEvent::poll_result(&evt),
            Some(0),
            "poll_result delivers the resolved value"
        );
        assert_no_gl_error("a SamplesPassed report + update");
    }

    #[test]
    fn flush_force_resolves_a_pending_event() {
        let Ok(_ctx) = GlContext::new() else {
            eprintln!("skipping: headless GL unavailable");
            return;
        };
        let counters = Counters::new();
        let evt = counters.report(CounterType::PrimitivesGenerated, 1.0, false);
        // SAFETY: a GL context is current.
        unsafe { gl::Finish() };
        // flush() blocks until this event's span resolves -- no update() call.
        evt.flush();
        assert_eq!(evt.result(), Some(0), "flush resolves the pending span");
    }

    #[test]
    fn accumulator_sums_across_reports_until_reset() {
        let Ok(_ctx) = GlContext::new() else {
            eprintln!("skipping: headless GL unavailable");
            return;
        };
        let counters = Counters::new();

        // Two no-draw spans: accumulator stays 0 across both.
        let a = counters.report(CounterType::SamplesPassed, 1.0, false);
        let b = counters.report(CounterType::SamplesPassed, 1.0, false);
        // SAFETY: a GL context is current.
        unsafe { gl::Finish() };
        counters.update();
        assert_eq!(a.result(), Some(0));
        assert_eq!(b.result(), Some(0));

        // A reset marks the running span to clear; the next report still
        // resolves to 0 (no draws), proving the clear path runs without error.
        counters.reset(CounterType::SamplesPassed);
        let c = counters.report(CounterType::SamplesPassed, 1.0, false);
        // SAFETY: a GL context is current.
        unsafe { gl::Finish() };
        counters.update();
        assert_eq!(c.result(), Some(0));
        assert_no_gl_error("a multi-report + reset SamplesPassed sequence");
    }

    #[test]
    fn invalid_flag_round_trips_through_the_event() {
        let Ok(_ctx) = GlContext::new() else {
            eprintln!("skipping: headless GL unavailable");
            return;
        };
        let counters = Counters::new();
        let evt = counters.report(CounterType::SamplesPassed, 1.0, false);
        // A clone shares the same state; mutate one handle, observe the other.
        let clone = evt.clone();
        assert!(!evt.invalid());
        evt.set_invalid(true);
        assert!(
            evt.invalid(),
            "set_invalid is observable on the originating handle"
        );
        assert!(clone.invalid(), "the invalid flag is shared across clones");
    }
}
