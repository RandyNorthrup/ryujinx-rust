// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! The render-thread command-stream engine.
//!
//! A backend renderer (e.g. an OpenGL context) is often **thread-affine** -- its
//! handle is `!Send + !Sync`, so it can only be touched from the one thread that
//! created it. The GAL [`Renderer`](crate::traits::Renderer) trait, however, is
//! `Send + Sync`. [`RenderThread`] bridges the two: it spawns a dedicated render
//! thread that *owns* the (possibly `!Send`) renderer `R`, and exposes a
//! `Send + Sync` handle that ships commands to that thread to run against `R`.
//!
//! `RenderThread<R>` is `Send + Sync` **for any `R`** -- `R` itself never appears
//! in the handle (it lives only on the render thread); only a lock-free
//! `crossbeam` channel of `Send` commands crosses the boundary. This is the spine
//! of the multithreaded GAL command stream (C# `Ryujinx.Graphics.GAL.Multithreading`),
//! on which the batched command stream and per-resource proxies are layered.

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::thread::JoinHandle;
use std::time::Duration;

use crossbeam::channel::{Receiver, RecvTimeoutError, Sender, TryRecvError, bounded, unbounded};
use parking_lot::Mutex;

/// Minimum wait used when backing off consecutive idle-flush timeouts so a
/// backend returning `Duration::ZERO` while the GPU is busy cannot spin.
const IDLE_FLUSH_BACKOFF_FLOOR: Duration = Duration::from_micros(250);

/// Maximum wait reached while backing off consecutive idle-flush timeouts
/// (unless the backend explicitly requested a longer timeout).
const IDLE_FLUSH_BACKOFF_CAP: Duration = Duration::from_millis(4);

/// Compute the wait duration for `rx.recv_timeout` on the render thread after
/// `consecutive_timeouts` back-to-back idle timeouts without incoming work.
///
/// The first timeout honors `timeout` verbatim (e.g. `500 us` for immediate
/// idle-bubble closure). If the backend kept the command buffer open because
/// the GPU is still busy, subsequent waits back off exponentially up to
/// `max(timeout, 4 ms)` so the render thread does not spin-loop.
#[inline]
fn idle_flush_wait_duration(timeout: Duration, consecutive_timeouts: u32) -> Duration {
    if consecutive_timeouts == 0 {
        return timeout;
    }
    let shift = consecutive_timeouts.min(4);
    let scaled = timeout
        .max(IDLE_FLUSH_BACKOFF_FLOOR)
        .saturating_mul(1u32 << shift);
    scaled.min(timeout.max(IDLE_FLUSH_BACKOFF_CAP))
}

/// A command shipped to the render thread: a closure run against the renderer.
type Command<R> = Box<dyn FnOnce(&mut R) + Send>;

/// A recycled unit of work that runs on the render thread and hands its own
/// storage back to its producer, so shipping one performs no heap allocation.
///
/// Type-erased because [`RenderThread`] accepts any `R`, while the batches
/// layered on top require a full backend renderer.
pub(super) trait RenderBatch<R>: Send {
    /// Execute against `renderer`, then recycle the batch.
    fn run(self: Box<Self>, renderer: &mut R);
}

/// Channel message sent to the render thread.
enum RenderMsg<R> {
    /// Execute an entire recycled command batch.
    Batch(Box<dyn RenderBatch<R>>),
    /// Execute a single command closure.
    Custom(Command<R>),
    /// Drain all prior messages and exit the render loop cleanly.
    Shutdown,
}

/// Called once when the render thread ends, see [`RenderThread::on_exit`].
type ExitHook = Box<dyn FnOnce() + Send>;

/// State shared by a [`RenderThread`] handle and its thread.
struct ThreadState {
    /// Set when shutdown is requested, or when the thread ends without that. Ensures
    /// `Shutdown` is sent at most once and turns later `run` calls into no-ops.
    closed: AtomicBool,
    /// Set when the thread ends: no command is run any more.
    dead: AtomicBool,
    /// What to call when the thread ends (`None` once it has).
    exit_hooks: Mutex<Option<Vec<ExitHook>>>,
}

/// The render thread's end of the channel.
///
/// Dropping it is what tells everybody else that the thread is gone. That also happens
/// when a command or the renderer's factory panics, so nobody is left waiting for a
/// command that will never run.
struct RenderQueue<R: 'static> {
    /// `None` only while being dropped.
    rx: Option<Receiver<RenderMsg<R>>>,
    state: Arc<ThreadState>,
}

impl<R: 'static> RenderQueue<R> {
    /// Run commands against `renderer` until shutdown.
    ///
    /// Consumes the queue, so that it is dropped before the renderer: tearing that down
    /// can take long, or not finish at all after a panic.
    fn serve(self, renderer: &mut R) {
        while let Some(Ok(msg)) = self.rx.as_ref().map(Receiver::recv) {
            match msg {
                RenderMsg::Batch(batch) => batch.run(renderer),
                RenderMsg::Custom(command) => command(renderer),
                RenderMsg::Shutdown => break,
            }
        }
    }

    /// Like [`Self::serve`], and flush overdue strict syncs while the queue is empty.
    fn serve_backend(self, renderer: &mut R)
    where
        R: crate::traits::BackendRenderer,
    {
        let Some(rx) = self.rx.as_ref() else {
            return;
        };
        let mut consecutive_idle_timeouts = 0u32;
        loop {
            let msg = match rx.try_recv() {
                Ok(msg) => {
                    consecutive_idle_timeouts = 0;
                    msg
                }
                Err(TryRecvError::Empty) => {
                    if let Some(timeout) = renderer.strict_flush_idle_timeout() {
                        let wait = idle_flush_wait_duration(timeout, consecutive_idle_timeouts);
                        match rx.recv_timeout(wait) {
                            Ok(msg) => {
                                consecutive_idle_timeouts = 0;
                                msg
                            }
                            Err(RecvTimeoutError::Timeout) => {
                                consecutive_idle_timeouts =
                                    consecutive_idle_timeouts.saturating_add(1);
                                renderer.flush_overdue_strict_sync();
                                continue;
                            }
                            Err(RecvTimeoutError::Disconnected) => break,
                        }
                    } else {
                        consecutive_idle_timeouts = 0;
                        match rx.recv() {
                            Ok(msg) => msg,
                            Err(_) => break,
                        }
                    }
                }
                Err(TryRecvError::Disconnected) => break,
            };
            match msg {
                RenderMsg::Batch(batch) => batch.run(renderer),
                RenderMsg::Custom(command) => command(renderer),
                RenderMsg::Shutdown => break,
            }
        }
    }
}

impl<R: 'static> Drop for RenderQueue<R> {
    fn drop(&mut self) {
        self.state.closed.store(true, Ordering::Release);
        self.state.dead.store(true, Ordering::Release);
        let hooks = self.state.exit_hooks.lock().take();
        for hook in hooks.into_iter().flatten() {
            hook();
        }
        // Drops what is still queued, and with it the senders that `invoke` callers wait
        // for. Anything sent from now on is handed back to its sender and dropped there.
        drop(self.rx.take());
    }
}

/// Owns a dedicated render thread that holds the renderer `R` and executes
/// commands against it in submission order.
///
/// Cloning is not provided; share via `Arc<RenderThread<R>>`.
pub struct RenderThread<R: 'static> {
    /// Lock-free MPSC sender (`crossbeam::channel::Sender` is `Sync`).
    sender: Sender<RenderMsg<R>>,
    /// Shared with the render thread.
    state: Arc<ThreadState>,
    /// The render thread's join handle (taken + joined on shutdown).
    handle: Mutex<Option<JoinHandle<()>>>,
}

impl<R: 'static> RenderThread<R> {
    /// Spawn the render thread, which runs `body` and ends with it.
    fn spawn<F>(body: F) -> Self
    where
        F: FnOnce(RenderQueue<R>) + Send + 'static,
    {
        let (tx, rx) = unbounded::<RenderMsg<R>>();
        let state = Arc::new(ThreadState {
            closed: AtomicBool::new(false),
            dead: AtomicBool::new(false),
            exit_hooks: Mutex::new(Some(Vec::new())),
        });
        let queue = RenderQueue {
            rx: Some(rx),
            state: Arc::clone(&state),
        };
        let handle = std::thread::Builder::new()
            .name("gal-render".to_owned())
            .stack_size(8 * 1024 * 1024)
            .spawn(move || body(queue))
            .expect("spawn render thread");
        Self {
            sender: tx,
            state,
            handle: Mutex::new(Some(handle)),
        }
    }

    /// Spawn the render thread for a [`BackendRenderer`](crate::traits::BackendRenderer),
    /// polling [`BackendRenderer::strict_flush_idle_timeout`](crate::traits::BackendRenderer::strict_flush_idle_timeout)
    /// when the queue goes empty so deferred strict/readback command buffers are
    /// never stranded waiting for new commands.
    ///
    /// # Panics
    ///
    /// Panics if the render thread cannot be spawned.
    #[must_use]
    pub fn new_backend<F>(factory: F) -> Self
    where
        R: crate::traits::BackendRenderer + 'static,
        F: FnOnce() -> R + Send + 'static,
    {
        Self::spawn(move |queue| {
            let mut renderer = factory();
            queue.serve_backend(&mut renderer);
        })
    }

    /// Spawn the render thread taking ownership of an already-constructed `Send`
    /// backend renderer `renderer` with idle strict-sync flushing.
    ///
    /// # Panics
    ///
    /// Panics if the render thread cannot be spawned.
    #[must_use]
    pub fn from_existing_backend(renderer: R) -> Self
    where
        R: crate::traits::BackendRenderer + Send + 'static,
    {
        Self::new_backend(move || renderer)
    }

    /// Fallible counterpart of [`Self::new_backend`].
    ///
    /// # Errors
    ///
    /// Returns the error produced by `factory` if renderer creation fails.
    ///
    /// # Panics
    ///
    /// Panics if the OS refuses to spawn the render thread.
    pub fn try_new_backend<F, E>(factory: F) -> Result<Self, E>
    where
        R: crate::traits::BackendRenderer + 'static,
        F: FnOnce() -> Result<R, E> + Send + 'static,
        E: Send + 'static,
    {
        let (init_tx, init_rx) = bounded::<Result<(), E>>(1);
        let thread = Self::spawn(move |queue| match factory() {
            Ok(mut renderer) => {
                let _ = init_tx.send(Ok(()));
                queue.serve_backend(&mut renderer);
            }
            Err(err) => {
                let _ = init_tx.send(Err(err));
            }
        });
        match init_rx.recv() {
            Ok(Ok(())) => Ok(thread),
            Ok(Err(err)) => {
                thread.shutdown();
                Err(err)
            }
            Err(_) => {
                thread.shutdown();
                panic!("render thread exited before completing initialization");
            }
        }
    }

    /// Spawn the render thread. `factory` runs **on the render thread** and
    /// constructs the renderer there (so `R` need not be `Send`).
    ///
    /// # Panics
    ///
    /// Panics if the render thread cannot be spawned.
    #[must_use]
    pub fn new<F>(factory: F) -> Self
    where
        F: FnOnce() -> R + Send + 'static,
    {
        Self::spawn(move |queue| {
            let mut renderer = factory();
            queue.serve(&mut renderer);
        })
    }

    /// Spawn the render thread taking ownership of an already-constructed `Send`
    /// backend renderer `renderer` (e.g. a pre-initialized `VulkanRenderer`).
    ///
    /// # Panics
    ///
    /// Panics if the render thread cannot be spawned.
    #[must_use]
    pub fn from_existing(renderer: R) -> Self
    where
        R: Send + 'static,
    {
        Self::new(move || renderer)
    }

    /// Spawn the render thread, running fallible `factory` on the thread and
    /// returning its error without panicking if initialization fails.
    ///
    /// # Errors
    ///
    /// Returns the error produced by `factory` if renderer creation fails.
    ///
    /// # Panics
    ///
    /// Panics if the OS refuses to spawn the render thread.
    pub fn try_new<F, E>(factory: F) -> Result<Self, E>
    where
        F: FnOnce() -> Result<R, E> + Send + 'static,
        E: Send + 'static,
    {
        let (init_tx, init_rx) = bounded::<Result<(), E>>(1);
        let thread = Self::spawn(move |queue| match factory() {
            Ok(mut renderer) => {
                let _ = init_tx.send(Ok(()));
                queue.serve(&mut renderer);
            }
            Err(err) => {
                let _ = init_tx.send(Err(err));
            }
        });
        match init_rx.recv() {
            Ok(Ok(())) => Ok(thread),
            Ok(Err(err)) => {
                thread.shutdown();
                Err(err)
            }
            Err(_) => {
                thread.shutdown();
                unreachable!("render thread exited before sending init status");
            }
        }
    }

    /// Returns whether new commands are ignored, because [`shutdown`](Self::shutdown)
    /// has been requested or the render thread has ended.
    #[must_use]
    pub fn is_closed(&self) -> bool {
        self.state.closed.load(Ordering::Acquire)
    }

    /// Returns whether the render thread has ended, be it by
    /// [`shutdown`](Self::shutdown) or by a panic. What was queued and has not run by
    /// then never will.
    #[must_use]
    pub fn is_dead(&self) -> bool {
        self.state.dead.load(Ordering::Acquire)
    }

    /// Call `hook` once the render thread has ended, also if it panicked. This is for
    /// waking threads that wait for a queued command by other means than
    /// [`invoke`](Self::invoke).
    ///
    /// Runs on the render thread, after [`is_dead`](Self::is_dead) is set and before the
    /// renderer is dropped, or right here if the thread has already ended. `hook` must
    /// not panic.
    pub fn on_exit<F>(&self, hook: F)
    where
        F: FnOnce() + Send + 'static,
    {
        let mut hooks = self.state.exit_hooks.lock();
        if let Some(hooks) = hooks.as_mut() {
            hooks.push(Box::new(hook));
            return;
        }
        drop(hooks);
        hook();
    }

    /// Queue `command` to run against the renderer (fire-and-forget, preserving
    /// submission order). Lock-free; a no-op once [closed](Self::is_closed).
    #[inline]
    pub fn run<F>(&self, command: F)
    where
        F: FnOnce(&mut R) + Send + 'static,
    {
        if self.is_closed() {
            return;
        }
        let _ = self.sender.send(RenderMsg::Custom(Box::new(command)));
    }

    /// Queue a recycled `batch`, in submission order with [`run`](Self::run). A
    /// no-op once [closed](Self::is_closed).
    #[inline]
    pub(super) fn run_batch(&self, batch: Box<dyn RenderBatch<R>>) {
        if self.is_closed() {
            return;
        }
        let _ = self.sender.send(RenderMsg::Batch(batch));
    }

    /// Queue `command` and block until the render thread produces its result.
    /// Used by read-back style operations (e.g. `get_buffer_data`).
    ///
    /// # Panics
    ///
    /// Panics if the render thread is shut down / dropped, or panics, before
    /// producing the result.
    pub fn invoke<T, F>(&self, command: F) -> T
    where
        F: FnOnce(&mut R) -> T + Send + 'static,
        T: Send + 'static,
    {
        let (result_tx, result_rx) = bounded::<T>(1);
        self.run(move |renderer| {
            let _ = result_tx.send(command(renderer));
        });
        result_rx
            .recv()
            .expect("render thread dropped before producing a result")
    }

    /// Stop the render thread: send a shutdown sentinel (so the loop ends after
    /// draining all prior queued commands) and join it. Idempotent.
    pub fn shutdown(&self) {
        if !self.state.closed.swap(true, Ordering::AcqRel) {
            let _ = self.sender.send(RenderMsg::Shutdown);
        }
        let handle = self.handle.lock().take();
        if let Some(handle) = handle {
            if handle.thread().id() != std::thread::current().id() {
                let _ = handle.join();
            }
        }
    }
}

impl<R: 'static> Drop for RenderThread<R> {
    fn drop(&mut self) {
        self.shutdown();
    }
}

#[cfg(test)]
mod tests {
    use super::RenderThread;
    use crossbeam::channel::{Receiver, bounded};
    use parking_lot::{Condvar, Mutex};
    use std::panic::{AssertUnwindSafe, catch_unwind};
    use std::rc::Rc;
    use std::sync::Arc;
    use std::sync::atomic::{AtomicI32, Ordering};
    use std::time::Duration;

    /// A deliberately `!Send` renderer (holds an `Rc`), to prove the engine can
    /// own a thread-affine renderer while staying `Send + Sync` itself.
    struct ThreadAffineRenderer {
        log: Rc<std::cell::RefCell<Vec<i32>>>,
        value: i32,
    }

    #[test]
    fn runs_commands_in_order_on_the_render_thread() {
        let rt = RenderThread::new(|| ThreadAffineRenderer {
            log: Rc::new(std::cell::RefCell::new(Vec::new())),
            value: 0,
        });

        for i in 1..=5 {
            rt.run(move |r| {
                r.value += i;
                r.log.borrow_mut().push(r.value);
            });
        }
        // Read the accumulated state back synchronously.
        let (sum, log) = rt.invoke(|r| (r.value, r.log.borrow().clone()));
        assert_eq!(sum, 15);
        assert_eq!(
            log,
            vec![1, 3, 6, 10, 15],
            "commands ran in submission order"
        );
    }

    #[test]
    fn invoke_returns_values_from_the_render_thread() {
        let rt = RenderThread::new(|| 10i32);
        assert_eq!(rt.invoke(|r| *r * 2), 20);
        rt.run(|r| *r += 5);
        assert_eq!(rt.invoke(|r| *r), 15);
    }

    #[test]
    fn is_send_and_sync_even_for_a_non_send_renderer() {
        fn assert_send_sync<T: Send + Sync>() {}
        // `ThreadAffineRenderer` is `!Send` (it holds an `Rc`), yet the handle is
        // `Send + Sync` -- the key property the GAL `Renderer` bound needs.
        assert_send_sync::<RenderThread<ThreadAffineRenderer>>();
    }

    #[test]
    fn shared_across_threads_via_arc() {
        let rt = Arc::new(RenderThread::new(|| 0i32));
        let counter = Arc::new(AtomicI32::new(0));

        let mut joins = Vec::new();
        for _ in 0..4 {
            let rt = Arc::clone(&rt);
            let counter = Arc::clone(&counter);
            joins.push(std::thread::spawn(move || {
                for _ in 0..25 {
                    rt.run(|r| *r += 1);
                }
                counter.fetch_add(rt.invoke(|r| *r), Ordering::AcqRel);
            }));
        }
        for j in joins {
            j.join().unwrap();
        }
        // All 100 increments ran on the single render thread.
        assert_eq!(rt.invoke(|r| *r), 100);
    }

    #[test]
    fn shutdown_is_idempotent_and_drains_queued_commands() {
        let observed = Arc::new(AtomicI32::new(0));
        let seen = Arc::clone(&observed);
        let rt = RenderThread::new(|| 0i32);
        for _ in 0..10 {
            rt.run(|r| *r += 1);
        }
        rt.run(move |r| seen.store(*r, Ordering::Release));
        rt.shutdown();
        rt.shutdown(); // idempotent
        assert_eq!(
            observed.load(Ordering::Acquire),
            10,
            "queued commands drained before exit"
        );
    }

    /// How long a wakeup may take before a test calls it a hang.
    const HANG: Duration = Duration::from_secs(10);

    /// A renderer whose teardown does not finish before the test lets it.
    struct StuckTeardown(Receiver<()>);

    impl Drop for StuckTeardown {
        fn drop(&mut self) {
            let _ = self.0.recv_timeout(HANG * 2);
        }
    }

    #[test]
    fn a_panic_fails_a_blocked_waiter_before_the_renderer_is_torn_down() {
        let (teardown_tx, teardown_rx) = bounded(1);
        let rt = Arc::new(RenderThread::new(move || StuckTeardown(teardown_rx)));
        let (panic_tx, panic_rx) = bounded::<()>(1);
        rt.run(move |_| {
            let _ = panic_rx.recv();
            panic!("simulated backend panic");
        });
        let (done_tx, done_rx) = bounded(1);
        let waiter = {
            let rt = Arc::clone(&rt);
            std::thread::spawn(move || {
                let result = catch_unwind(AssertUnwindSafe(|| rt.invoke(|_| ())));
                let _ = done_tx.send(result.is_err());
            })
        };
        assert!(
            done_rx.recv_timeout(Duration::from_millis(50)).is_err(),
            "the waiter is blocked"
        );
        assert!(!rt.is_closed());
        assert!(!rt.is_dead());

        panic_tx.send(()).expect("render thread");
        assert_eq!(done_rx.recv_timeout(HANG), Ok(true), "the waiter hangs");
        waiter.join().expect("waiter");
        assert!(rt.is_dead());

        // Later commands are dropped instead of queued for nobody.
        assert!(rt.is_closed());
        let payload = Arc::new(());
        let queued = Arc::clone(&payload);
        rt.run(move |_| drop(queued));
        assert_eq!(Arc::strong_count(&payload), 1);
        assert!(catch_unwind(AssertUnwindSafe(|| rt.invoke(|_| ()))).is_err());

        drop(teardown_tx);
        rt.shutdown();
    }

    #[test]
    fn exit_hooks_wake_condvar_waiters() {
        let end_by_panic: fn(&RenderThread<i32>) = |rt| rt.run(|_| panic!("simulated panic"));
        let end_by_shutdown: fn(&RenderThread<i32>) = RenderThread::shutdown;
        for end in [end_by_panic, end_by_shutdown] {
            let rt = RenderThread::new(|| 0i32);
            let signal = Arc::new((Mutex::new(false), Condvar::new()));
            let hook = Arc::clone(&signal);
            rt.on_exit(move || {
                *hook.0.lock() = true;
                hook.1.notify_all();
            });
            rt.invoke(|_| ());
            assert!(!*signal.0.lock(), "the thread is still running");

            let (waiting_tx, waiting_rx) = bounded(1);
            let waiter = {
                let signal = Arc::clone(&signal);
                std::thread::spawn(move || {
                    let mut closed = signal.0.lock();
                    let _ = waiting_tx.send(());
                    !signal
                        .1
                        .wait_while_for(&mut closed, |closed| !*closed, HANG)
                        .timed_out()
                })
            };
            waiting_rx.recv().expect("waiter");
            end(&rt);
            assert!(waiter.join().expect("waiter"), "the waiter hangs");

            // A hook that comes too late still wakes whoever depends on it.
            rt.shutdown();
            assert!(rt.is_dead());
            let (late_tx, late_rx) = bounded(1);
            rt.on_exit(move || late_tx.send(()).expect("receiver"));
            assert_eq!(late_rx.try_recv(), Ok(()));
        }
    }

    #[test]
    fn a_panicking_factory_ends_the_thread() {
        let rt = RenderThread::<i32>::new(|| panic!("simulated factory panic"));
        let (exit_tx, exit_rx) = bounded(1);
        rt.on_exit(move || exit_tx.send(()).expect("receiver"));
        assert_eq!(exit_rx.recv_timeout(HANG), Ok(()));
        assert!(rt.is_dead());
        assert!(catch_unwind(AssertUnwindSafe(|| rt.invoke(|r| *r))).is_err());
    }

    #[test]
    fn a_failing_factory_returns_its_error() {
        let failed = RenderThread::<i32>::try_new(|| Err("no device"));
        assert_eq!(failed.err(), Some("no device"));
        let rt = RenderThread::try_new(|| Ok::<_, ()>(7i32)).expect("renderer");
        assert_eq!(rt.invoke(|r| *r), 7);
    }

    #[test]
    fn idle_flush_wait_duration_backs_off_without_spinning() {
        use super::idle_flush_wait_duration;

        let base = Duration::from_micros(500);
        assert_eq!(
            idle_flush_wait_duration(base, 0),
            Duration::from_micros(500)
        );
        assert_eq!(idle_flush_wait_duration(base, 1), Duration::from_millis(1));
        assert_eq!(idle_flush_wait_duration(base, 2), Duration::from_millis(2));
        assert_eq!(idle_flush_wait_duration(base, 3), Duration::from_millis(4));
        assert_eq!(idle_flush_wait_duration(base, 50), Duration::from_millis(4));

        // Zero timeout on first tick is honored, then backed off so busy GPU never spins.
        assert_eq!(idle_flush_wait_duration(Duration::ZERO, 0), Duration::ZERO);
        assert_eq!(
            idle_flush_wait_duration(Duration::ZERO, 1),
            Duration::from_micros(500)
        );
        assert_eq!(
            idle_flush_wait_duration(Duration::ZERO, 10),
            Duration::from_millis(4)
        );

        // Explicit longer backend timeouts are never shortened or inflated.
        let long = Duration::from_millis(10);
        assert_eq!(idle_flush_wait_duration(long, 0), long);
        assert_eq!(idle_flush_wait_duration(long, 5), long);
    }
}
