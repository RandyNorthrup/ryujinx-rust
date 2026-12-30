// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! Lightweight persistent worker pool for parallel texture block decoding and
//! encoding (ASTC -> RGBA8, ASTC -> BC7, RGBA8 -> BC7) without per-mip /
//! per-layer OS thread spawn storms.

use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Condvar, Mutex, OnceLock};

struct JobState {
    generation: u64,
    item_count: usize,
    /// Type-erased pointer to `&(dyn Fn(usize) + Sync)` valid strictly while
    /// `active_workers > 0` and the submitting thread is waiting inside
    /// [`PersistentPool::parallel_for`].
    task_fn: Option<*const (dyn Fn(usize) + Sync)>,
    active_workers: usize,
}

// SAFETY: `task_fn` points to a `Sync` closure reference whose stack frame
// stays alive until all workers decrement `active_workers` to zero.
unsafe impl Send for JobState {}

struct PersistentPool {
    worker_count: usize,
    /// Serializes concurrent `parallel_for` callers onto the shared worker pool.
    submit_lock: Mutex<()>,
    /// Lock-free work-stealing index shared by the caller and all workers.
    next_item: AtomicUsize,
    state: Mutex<JobState>,
    wake_workers: Condvar,
    wake_caller: Condvar,
}

impl PersistentPool {
    fn new() -> Self {
        let n = std::thread::available_parallelism()
            .map(std::num::NonZeroUsize::get)
            .unwrap_or(1);
        let total_threads = if n <= 6 {
            n.min(2)
        } else if n <= 8 {
            3
        } else {
            (n / 2).clamp(2, 8)
        };
        let worker_count = total_threads.saturating_sub(1);

        Self {
            worker_count,
            submit_lock: Mutex::new(()),
            next_item: AtomicUsize::new(0),
            state: Mutex::new(JobState {
                generation: 0,
                item_count: 0,
                task_fn: None,
                active_workers: 0,
            }),
            wake_workers: Condvar::new(),
            wake_caller: Condvar::new(),
        }
    }

    fn spawn_workers(pool: &'static Self) {
        for idx in 0..pool.worker_count {
            let _ = std::thread::Builder::new()
                .name(format!("tex-worker-{idx}"))
                .spawn(move || pool.worker_loop());
        }
    }

    fn worker_loop(&'static self) {
        ryujinx_common::system_interop::lower_current_thread_priority();
        let mut seen_gen = 0u64;
        loop {
            let (cur_gen, item_count, fn_ptr) = {
                let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
                while st.generation == seen_gen {
                    st = self
                        .wake_workers
                        .wait(st)
                        .unwrap_or_else(|e| e.into_inner());
                }
                seen_gen = st.generation;
                (seen_gen, st.item_count, st.task_fn)
            };

            if let Some(ptr) = fn_ptr {
                // SAFETY: The submitting thread holds `submit_lock` and blocks on
                // `wake_caller` (including via Drop guard on panic) until
                // `active_workers == 0`, so `ptr` stays valid for the duration.
                let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                    let f: &(dyn Fn(usize) + Sync) = unsafe { &*ptr };
                    self.drain_items(item_count, f);
                }));
            }

            let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
            debug_assert_eq!(st.generation, cur_gen);
            st.active_workers = st.active_workers.saturating_sub(1);
            if st.active_workers == 0 {
                self.wake_caller.notify_one();
            }
        }
    }

    #[inline]
    fn drain_items(&self, item_count: usize, f: &(dyn Fn(usize) + Sync)) {
        loop {
            let idx = self.next_item.fetch_add(1, Ordering::Relaxed);
            if idx >= item_count {
                break;
            }
            f(idx);
        }
    }

    fn parallel_for(&'static self, item_count: usize, f: &(dyn Fn(usize) + Sync)) {
        if item_count <= 1 || self.worker_count == 0 {
            for idx in 0..item_count {
                f(idx);
            }
            return;
        }

        let _submit_guard = self.submit_lock.lock().unwrap_or_else(|e| e.into_inner());

        // SAFETY: We erase only the lifetime of `f` into a raw pointer; `WaitGuard`
        // guarantees all workers finish and `st.task_fn` is cleared before this
        // function can return (even if `f` panics on the calling thread).
        let fn_ptr: *const (dyn Fn(usize) + Sync) = unsafe {
            std::mem::transmute::<*const (dyn Fn(usize) + Sync + '_), *const (dyn Fn(usize) + Sync)>(
                f as *const (dyn Fn(usize) + Sync + '_),
            )
        };

        self.next_item.store(0, Ordering::Release);
        {
            let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
            st.item_count = item_count;
            st.task_fn = Some(fn_ptr);
            st.active_workers = self.worker_count;
            st.generation = st.generation.wrapping_add(1);
        }
        self.wake_workers.notify_all();

        struct WaitGuard<'a>(&'a PersistentPool);
        impl Drop for WaitGuard<'_> {
            fn drop(&mut self) {
                let mut st = self.0.state.lock().unwrap_or_else(|e| e.into_inner());
                while st.active_workers > 0 {
                    st = self
                        .0
                        .wake_caller
                        .wait(st)
                        .unwrap_or_else(|e| e.into_inner());
                }
                st.task_fn = None;
            }
        }
        let _wait_guard = WaitGuard(self);

        self.drain_items(item_count, f);
    }
}

fn global_pool() -> &'static PersistentPool {
    static POOL: OnceLock<PersistentPool> = OnceLock::new();
    POOL.get_or_init(|| {
        // Initialize struct first, then spawn workers referencing the &'static pool.
        PersistentPool::new()
    })
}

fn ensure_pool_started() -> &'static PersistentPool {
    static STARTED: OnceLock<()> = OnceLock::new();
    let pool = global_pool();
    STARTED.get_or_init(|| {
        PersistentPool::spawn_workers(pool);
    });
    pool
}

/// Number of total parallel threads (persistent workers + calling thread).
#[inline]
pub(crate) fn worker_threads() -> usize {
    global_pool().worker_count + 1
}

/// Execute `f(idx)` for every `idx` in `0..item_count` across the persistent
/// texture worker pool (plus the calling thread) using lock-free work stealing.
pub(crate) fn parallel_for<F>(item_count: usize, f: F)
where
    F: Fn(usize) + Sync,
{
    if item_count <= 1 || global_pool().worker_count == 0 {
        for idx in 0..item_count {
            f(idx);
        }
        return;
    }
    ensure_pool_started().parallel_for(item_count, &f);
}
