// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! Compute pipelines compiled ahead of their first dispatch.
//!
//! Large compute shaders take the driver seconds each. The ones known from the shader
//! disk cache are looked up in the driver's pipeline cache while the game loads, or
//! compiled in parallel if the driver cannot tell which are missing. What is left after
//! that goes to a low-priority worker that pauses while the render thread compiles
//! something itself, and a dispatch that gets there first takes over whatever has not
//! been started. Loading does not wait for programs beyond a time limit, so the worker looks
//! up those that arrive later before it compiles anything.
//!
//! A dispatch that finds its pipeline missing usually is the first of many: a new scene
//! uses programs that were also first used one after the other. More workers then
//! compile the programs that followed it until the storm is over, unless an allocation has
//! just failed for lack of VRAM. Programs that the game creates while it runs are not in the
//! disk cache yet, so they are compiled the same way from the moment they are translated,
//! without waiting for their dispatch.
//!
//! While RAM is short, a storm gets a single worker, and what nobody is about to need waits.
//!
//! Little free VRAM alone does not end a storm. Compiling nine shaders of Kirby Air Riders
//! took the NVIDIA driver 4 MiB of VRAM, no matter if one or three threads did it, and 70 to
//! 130 MiB of RAM.
//!
//! They share the caches of [`crate::driver_cache`]. On NVIDIA (driver 620.85.02, GTX 1650, six
//! cores), 24 compute shaders of Kirby Air Riders took 19.7 s with one thread and about
//! 9 s with four, no matter if these shared a cache, merged one of their own after each
//! compile, or used none. Creating a pipeline that is in the cache took 1 to 10 ms, so
//! finished pipelines do not have to be kept in VRAM for the storm either.
//!
//! As in [`crate::graphics_prewarm`], nothing here destroys a pipeline while another thread
//! creates one. Compute pipelines are created by several threads at once on every driver. On
//! NVIDIA, that takes programs whose pipelines belong into different caches.

use std::collections::{HashMap, HashSet, VecDeque};
use std::sync::{Arc, OnceLock};
use std::time::{Duration, Instant};

use ash::vk;
use parking_lot::{Condvar, Mutex, MutexGuard};
use ryujinx_graphics_gal::ShaderStage;

use crate::compile_gate::{CompileGate, trim_heap_after_compile};
use crate::device::ForegroundCompiles;
use crate::driver_cache::{CheckpointTimer, DriverPipelineCache, PsoWork};
use crate::pipeline_cache::{ComputePipelineKey, create_compute_pipeline_with_flags};
use crate::program::CompressedSpirv;

#[cfg(windows)]
mod os_priority {
    use core::ffi::c_void;

    const THREAD_SET_INFORMATION: u32 = 0x0020;
    const THREAD_PRIORITY_NORMAL: i32 = 0;

    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn GetCurrentThreadId() -> u32;
        fn OpenThread(
            dw_desired_access: u32,
            b_inherit_handle: i32,
            dw_thread_id: u32,
        ) -> *mut c_void;
        fn SetThreadPriority(h_thread: *mut c_void, n_priority: i32) -> i32;
        fn CloseHandle(h_object: *mut c_void) -> i32;
    }

    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub(super) struct WorkerThreadId(u32);

    impl WorkerThreadId {
        pub(super) fn current() -> Option<Self> {
            // SAFETY: `GetCurrentThreadId` has no preconditions and returns the calling
            // thread's OS identifier.
            let tid = unsafe { GetCurrentThreadId() };
            (tid != 0).then_some(Self(tid))
        }
    }

    /// Temporarily boost a lowered-priority worker thread back to normal priority
    /// while the foreground render thread waits on its compile.
    ///
    /// Caller must hold `PrewarmState` lock so the worker cannot exit and recycle
    /// its OS thread ID while `OpenThread` / `SetThreadPriority` runs.
    /// Returns whether that worked.
    pub(super) fn boost_to_normal(target: WorkerThreadId) -> bool {
        // SAFETY: `target.0` identifies a live worker thread prevented from exiting
        // by the held `PrewarmState` lock; the handle is closed before returning.
        unsafe {
            let handle = OpenThread(THREAD_SET_INFORMATION, 0, target.0);
            if handle.is_null() {
                return false;
            }
            let boosted = SetThreadPriority(handle, THREAD_PRIORITY_NORMAL) != 0;
            let _ = CloseHandle(handle);
            boosted
        }
    }

    /// Restore the calling worker thread back to lowered background priority.
    pub(super) fn restore_lowered() {
        ryujinx_common::system_interop::lower_current_thread_priority();
    }
}

#[cfg(target_os = "linux")]
mod os_priority {
    const PRIO_PROCESS: core::ffi::c_int = 0;

    #[cfg(target_arch = "x86_64")]
    const SYS_GETTID: core::ffi::c_long = 186;
    #[cfg(any(target_arch = "aarch64", target_arch = "riscv64"))]
    const SYS_GETTID: core::ffi::c_long = 178;
    #[cfg(target_arch = "x86")]
    const SYS_GETTID: core::ffi::c_long = 224;

    unsafe extern "C" {
        #[cfg(any(
            target_arch = "x86_64",
            target_arch = "aarch64",
            target_arch = "riscv64",
            target_arch = "x86"
        ))]
        fn syscall(num: core::ffi::c_long, ...) -> core::ffi::c_long;
        fn getpriority(which: core::ffi::c_int, who: u32) -> core::ffi::c_int;
        fn setpriority(
            which: core::ffi::c_int,
            who: u32,
            prio: core::ffi::c_int,
        ) -> core::ffi::c_int;
    }

    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub(super) struct WorkerThreadId {
        tid: u32,
        normal_nice: core::ffi::c_int,
    }

    impl WorkerThreadId {
        pub(super) fn current() -> Option<Self> {
            #[cfg(any(
                target_arch = "x86_64",
                target_arch = "aarch64",
                target_arch = "riscv64",
                target_arch = "x86"
            ))]
            {
                // SAFETY: `SYS_GETTID` takes no arguments and returns the calling thread's
                // kernel TID; `getpriority(PRIO_PROCESS, 0)` reads its current nice value.
                let (raw_tid, normal_nice) =
                    unsafe { (syscall(SYS_GETTID), getpriority(PRIO_PROCESS, 0)) };
                let tid = u32::try_from(raw_tid).ok()?;
                (tid != 0).then_some(Self { tid, normal_nice })
            }
            #[cfg(not(any(
                target_arch = "x86_64",
                target_arch = "aarch64",
                target_arch = "riscv64",
                target_arch = "x86"
            )))]
            {
                None
            }
        }
    }

    /// Best-effort priority boost of a Linux worker thread back to its pre-lowered
    /// nice value. Returns whether that worked, which it does not without `CAP_SYS_NICE`
    /// or `RLIMIT_NICE`.
    pub(super) fn boost_to_normal(target: WorkerThreadId) -> bool {
        // SAFETY: `setpriority` takes plain integers; caller holds `PrewarmState`
        // lock so `target.tid` remains a live thread of this process.
        unsafe { setpriority(PRIO_PROCESS, target.tid, target.normal_nice) == 0 }
    }

    /// Restore the calling worker thread back to lowered background priority.
    pub(super) fn restore_lowered() {
        ryujinx_common::system_interop::lower_current_thread_priority();
    }
}

#[cfg(not(any(windows, target_os = "linux")))]
mod os_priority {
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub(super) struct WorkerThreadId;

    impl WorkerThreadId {
        pub(super) const fn current() -> Option<Self> {
            None
        }
    }

    pub(super) const fn boost_to_normal(_target: WorkerThreadId) -> bool {
        false
    }

    pub(super) fn restore_lowered() {
        ryujinx_common::system_interop::lower_current_thread_priority();
    }
}

use os_priority::WorkerThreadId;

/// Compiled pipelines kept alive for their first dispatch on GPUs with plenty of
/// memory; the device passes a lower cap on low-VRAM GPUs. Beyond the cap, only the
/// driver cache keeps what was compiled.
pub const MAX_PREWARMED_LIVE_PIPELINES: usize = 1024;

/// Stack size of the workers; shader compilers recurse deeply.
const WORKER_STACK_BYTES: usize = 8 * 1024 * 1024;

/// How often a paused worker checks whether the render thread is done compiling.
const FOREGROUND_POLL: Duration = Duration::from_millis(15);

/// How often a worker that waits for RAM checks whether there is enough of it.
const ROOM_POLL: Duration = Duration::from_millis(500);

/// Pause between two jobs on small CPUs, so workers do not take every idle slot.
const JOB_PAUSE: Duration = Duration::from_millis(4);

/// Pipelines that pile up on the device before a thread waits until they can be destroyed.
const PENDING_DESTROY_BATCH: usize = 32;

/// Number of workers for a CPU with `threads` hardware threads. They run during gameplay,
/// so most of the CPU has to stay free for the guest and the render thread.
const fn worker_limit(threads: usize) -> usize {
    if threads > 8 { 2 } else { 1 }
}

/// Most RAM, in GiB, with which a host counts as low on memory.
const LOW_MEMORY_GIB: u64 = 20;

/// Number of workers during a storm. The render thread is stalled then and the guest
/// waits for it, so only two hardware threads are left to them.
///
/// Each worker takes the driver's compiler a lot of RAM, so there are only two if
/// `is_limited`, for a slow driver, or with up to [`LOW_MEMORY_GIB`] of it (0 if unknown),
/// and at most four otherwise.
fn storm_worker_limit(threads: usize, is_limited: bool, memory_gib: u64) -> usize {
    let max = if is_limited || memory_gib <= LOW_MEMORY_GIB {
        2
    } else {
        4
    };
    threads.saturating_sub(2).clamp(2, max)
}

/// How far ahead of a program that stalled a dispatch others are promoted. Program IDs
/// follow the order in which the game first used the programs. In five recorded sessions
/// of Kirby Air Riders, 93 to 99 % of the stalls were within this distance after an
/// earlier one. Looking the same distance back too would have caught at most 2 % more,
/// for 20 to 50 % more promoted programs.
const STORM_REACH: u64 = 64;

/// How long after the last stall promoted jobs lose their priority, so that workers do
/// not take the CPU away from the game for a storm that has passed.
const STORM_TIMEOUT: Duration = Duration::from_secs(5);

fn cpu_threads() -> usize {
    std::thread::available_parallelism().map_or(1, usize::from)
}

/// RAM of the host in GiB, or 0 if unknown.
fn host_memory_gib() -> u64 {
    static MEMORY_GIB: OnceLock<u64> = OnceLock::new();
    *MEMORY_GIB.get_or_init(|| {
        ryujinx_common::system_interop::total_physical_memory_bytes() / (1024 * 1024 * 1024)
    })
}

/// A compute pipeline to compile.
#[derive(Clone)]
pub struct ComputeJob {
    /// Identifies the pipeline. The layout has to stay alive until the job is done.
    pub key: ComputePipelineKey,
    /// LZ4-compressed SPIR-V of the program, by stage.
    pub(crate) spirv: CompressedSpirv,
    /// Subgroup size the shader requires, if any.
    pub subgroup_size: Option<u32>,
    /// Whether `VK_PIPELINE_SHADER_STAGE_CREATE_REQUIRE_FULL_SUBGROUPS_BIT` must be
    /// set on the compute shader stage (matching `PipelineCacheStore::get_or_create_compute`).
    pub require_full_subgroups: bool,
}

#[derive(Clone, Copy, Default)]
struct CompilingEntry {
    /// OS thread ID of a lowered-priority prewarm worker compiling this pipeline
    /// (`None` when compiled synchronously on a normal-priority foreground thread).
    worker_thread: Option<WorkerThreadId>,
    /// True once a waiting foreground `claim()` boosted this worker back to normal
    /// priority so the worker restores its lowered priority on `finish()`.
    boosted: bool,
    /// Whether a worker compiles this at a low priority, because nobody was about to need
    /// it when it started.
    calm: bool,
    /// Whether a worker compiles this because the render thread is about to need it.
    promoted: bool,
}

#[derive(Default)]
struct PrewarmState {
    /// Jobs no worker has started: first the promoted ones, then the others by program
    /// ID, which is the order in which the game first used them.
    queue: VecDeque<ComputeJob>,
    /// Number of jobs at the front of `queue` that a storm is about to need.
    promoted: usize,
    /// Pipelines that were queued without a look into the driver cache. Those that are no
    /// longer in `queue` do not matter anymore.
    to_look_up: VecDeque<ComputePipelineKey>,
    /// When a dispatch last had to wait for a pipeline, or the game created a program that
    /// it is about to dispatch.
    last_stall: Option<Instant>,
    /// Whether the render thread waits for a worker instead of compiling something itself.
    claim_waits: bool,
    /// Pipelines that the driver cache already had at startup.
    found_at_startup: usize,
    /// Pipelines that the workers found in the driver cache since that was last logged.
    found_later: usize,
    /// When to save the driver cache next.
    checkpoint: CheckpointTimer,
    /// Pipelines being compiled right now, on any thread.
    compiling: HashMap<ComputePipelineKey, CompilingEntry>,
    /// Pipelines compiled ahead of time, including those that were not kept alive.
    compiled: HashSet<ComputePipelineKey>,
    /// Compiled pipelines waiting for their first dispatch.
    ready: HashMap<ComputePipelineKey, vk::Pipeline>,
    /// Reference counts of foreground `claim()` callers currently blocked waiting on
    /// an in-flight compile for `key`. When non-zero, `finish()` retains the compiled
    /// pipeline in `ready` for direct handoff even when `max_live_programs == 0`.
    waiters: HashMap<ComputePipelineKey, usize>,
    /// Pipelines that nobody can claim anymore, until [`ComputePrewarmer::destroy_pending`]
    /// gets to them.
    pending_destroy: Vec<vk::Pipeline>,
    /// Programs deleted while their pipeline was being compiled.
    deleted: HashSet<u64>,
    /// Running worker threads.
    workers: usize,
    /// How many of them wait for enough RAM, which may take the whole session.
    sleeping_workers: usize,
    /// Number of real pipeline compiles (not cache-only lookups) that returned `None`.
    failed: u32,
    /// Set at teardown: nothing new is started or kept.
    stopped: bool,
    /// Unused pipelines that may stay alive; 0 keeps none.
    max_live_programs: usize,
}

impl PrewarmState {
    fn new(max_live_programs: usize) -> Self {
        Self {
            max_live_programs,
            ..Self::default()
        }
    }

    /// Reserve `key` for the calling thread to compile. Returns `false` if that is
    /// already done or under way.
    fn begin(&mut self, key: ComputePipelineKey) -> bool {
        if self.stopped || self.compiled.contains(&key) || self.compiling.contains_key(&key) {
            return false;
        }
        self.reserve(key);
        true
    }

    /// Reserve `key` even if it was compiled before, for a dispatch that needs a
    /// pipeline which was not kept alive.
    fn reserve(&mut self, key: ComputePipelineKey) {
        self.compiling.insert(key, CompilingEntry::default());
        self.remove_queued(|job| job.key == key);
    }

    /// Drop all queued jobs that match.
    fn remove_queued(&mut self, matches: impl Fn(&ComputeJob) -> bool) {
        let promoted = self.queue.iter().take(self.promoted);
        self.promoted -= promoted.filter(|job| matches(job)).count();
        self.queue.retain(|job| !matches(job));
    }

    /// Move the queued jobs of up to `reach` programs after `program_id` to the front of
    /// the queue, and return how many there are.
    fn promote_near(&mut self, program_id: u64, reach: u64) -> usize {
        let last = program_id.saturating_add(reach);
        let promoted_before = self.promoted;
        let mut near = Vec::new();
        let mut others = VecDeque::with_capacity(self.queue.len());
        for (index, job) in self.queue.drain(..).enumerate() {
            if job.key.program_id > program_id && job.key.program_id <= last {
                self.promoted += usize::from(index >= promoted_before);
                near.push(job);
            } else {
                others.push_back(job);
            }
        }
        near.sort_by_key(|job| job.key.program_id);
        let count = near.len();
        self.queue = near.into();
        self.queue.append(&mut others);
        count
    }

    /// Whether promoted jobs are waiting, which workers do not pause for anything.
    /// Demotes them if the last stall was too long ago at `now`.
    fn is_storm(&mut self, now: Instant, foreground_busy: bool) -> bool {
        let passed = self
            .last_stall
            .is_none_or(|stall| now.saturating_duration_since(stall) >= STORM_TIMEOUT);
        if passed && !foreground_busy {
            self.promoted = 0;
        }
        self.promoted > 0
    }

    /// Whether the pipeline of `key` needs no new job.
    fn is_known(&self, key: ComputePipelineKey) -> bool {
        self.stopped
            || self.compiled.contains(&key)
            || self.compiling.contains_key(&key)
            || self.queue.iter().any(|queued| queued.key == key)
    }

    /// Queue `job` behind the other promoted ones, unless [`Self::is_known`].
    fn push_promoted(&mut self, job: ComputeJob) -> bool {
        let known = self.is_known(job.key);
        if !known {
            self.queue.insert(self.promoted, job);
            self.promoted += 1;
        }
        !known
    }

    /// Queue `job` among those that are not promoted, unless [`Self::is_known`].
    fn push(&mut self, job: ComputeJob) -> bool {
        let known = self.is_known(job.key);
        if !known {
            let mut others = self.queue.iter().skip(self.promoted);
            let later = others.position(|queued| queued.key.program_id > job.key.program_id);
            let index = later.map_or(self.queue.len(), |later| self.promoted + later);
            self.queue.insert(index, job);
        }
        !known
    }

    /// Start the first queued job.
    fn next_job(&mut self, worker_thread: Option<WorkerThreadId>) -> Option<ComputeJob> {
        let job = self.queue.pop_front()?;
        self.promoted = self.promoted.saturating_sub(1);
        self.compiling.insert(
            job.key,
            CompilingEntry {
                worker_thread,
                ..CompilingEntry::default()
            },
        );
        Some(job)
    }

    /// [`Self::next_job`] for a job that nobody is about to need.
    fn next_calm_job(&mut self, worker_thread: Option<WorkerThreadId>) -> Option<ComputeJob> {
        let job = self.next_job(worker_thread)?;
        if let Some(entry) = self.compiling.get_mut(&job.key) {
            entry.calm = true;
        }
        Some(job)
    }

    /// [`Self::next_job`] for a job that the render thread is about to need. `boosted` has
    /// the worker lower its priority again afterwards.
    fn next_promoted_job(
        &mut self,
        worker_thread: Option<WorkerThreadId>,
        boosted: bool,
    ) -> Option<ComputeJob> {
        let job = self.next_job(worker_thread)?;
        if let Some(entry) = self.compiling.get_mut(&job.key) {
            entry.promoted = true;
            entry.boosted = boosted;
        }
        Some(job)
    }

    /// Take the first promoted queued job that the driver cache may already have.
    fn next_promoted_look_up(
        &mut self,
        worker_thread: Option<WorkerThreadId>,
    ) -> Option<ComputeJob> {
        if self.promoted == 0 || self.to_look_up.is_empty() {
            return None;
        }
        let mut idx = 0;
        while idx < self.to_look_up.len() {
            let key = self.to_look_up[idx];
            if let Some(q_idx) = self
                .queue
                .iter()
                .take(self.promoted)
                .position(|job| job.key == key)
            {
                self.to_look_up.remove(idx);
                self.promoted -= 1;
                self.compiling.insert(
                    key,
                    CompilingEntry {
                        worker_thread,
                        promoted: true,
                        ..CompilingEntry::default()
                    },
                );
                return self.queue.remove(q_idx);
            }
            idx += 1;
        }
        None
    }

    /// Take the first queued job that the driver cache may already have.
    fn next_look_up(&mut self, worker_thread: Option<WorkerThreadId>) -> Option<ComputeJob> {
        while let Some(key) = self.to_look_up.pop_front() {
            let Some(index) = self.queue.iter().position(|job| job.key == key) else {
                continue;
            };
            self.promoted -= usize::from(index < self.promoted);
            self.compiling.insert(
                key,
                CompilingEntry {
                    worker_thread,
                    calm: true,
                    ..CompilingEntry::default()
                },
            );
            return self.queue.remove(index);
        }
        None
    }

    /// Whether a worker compiles something that the render thread is about to need.
    fn has_storm_compile(&self) -> bool {
        self.compiling.values().any(|entry| entry.promoted)
    }

    /// Whether the render thread waits for a pipeline, or is about to.
    fn is_urgent(&self) -> bool {
        self.promoted > 0 || self.has_storm_compile() || !self.waiters.is_empty()
    }

    /// Number of pipelines that are being compiled at a low priority.
    fn calm_compiles(&self) -> usize {
        self.compiling.values().filter(|entry| entry.calm).count()
    }

    /// Number of pipelines currently being compiled by background workers (calm or promoted),
    /// excluding foreground `claim()` reservations.
    fn active_worker_compiles(&self) -> usize {
        self.compiling
            .values()
            .filter(|entry| entry.calm || entry.promoted)
            .count()
    }

    /// Mark an in-flight worker compile for `key` as priority-boosted once,
    /// returning its OS thread ID so the caller can raise it to normal priority.
    fn boost_if_worker(&mut self, key: ComputePipelineKey) -> Option<WorkerThreadId> {
        let entry = self.compiling.get_mut(&key)?;
        if entry.boosted {
            return None;
        }
        let tid = entry.worker_thread?;
        entry.boosted = true;
        Some(tid)
    }

    /// Register a foreground `claim()` caller waiting on an in-flight compile of `key`.
    fn add_waiter(&mut self, key: ComputePipelineKey) {
        *self.waiters.entry(key).or_insert(0) += 1;
    }

    /// Unregister a waiting foreground `claim()` caller. Returns `true` if no
    /// waiters remain for `key`.
    fn remove_waiter(&mut self, key: ComputePipelineKey) -> bool {
        if let Some(count) = self.waiters.get_mut(&key) {
            *count -= 1;
            if *count == 0 {
                self.waiters.remove(&key);
                return true;
            }
            return false;
        }
        true
    }

    /// Record the outcome for a key reserved earlier. Returns `(unused_pipeline, was_boosted)`.
    /// The caller has to destroy the unused pipeline, which there is no room or use for.
    fn finish(
        &mut self,
        key: ComputePipelineKey,
        pipeline: Option<vk::Pipeline>,
    ) -> (Option<vk::Pipeline>, bool) {
        let was_boosted = self
            .compiling
            .remove(&key)
            .is_some_and(|entry| entry.boosted);
        let deleted = self.deleted.remove(&key.program_id);
        let Some(pipeline) = pipeline else {
            return (None, was_boosted);
        };
        if deleted || self.stopped {
            return (Some(pipeline), was_boosted);
        }
        self.compiled.insert(key);
        let has_waiter = self.waiters.contains_key(&key);
        if !has_waiter && self.ready.len() >= self.max_live_programs {
            return (Some(pipeline), was_boosted);
        }
        (self.ready.insert(key, pipeline), was_boosted)
    }

    /// Forget a deleted program and return its unused pipelines.
    fn evict(&mut self, program_id: u64) -> Vec<vk::Pipeline> {
        self.remove_queued(|job| job.key.program_id == program_id);
        self.compiled.retain(|key| key.program_id != program_id);
        if self
            .compiling
            .keys()
            .any(|key| key.program_id == program_id)
        {
            self.deleted.insert(program_id);
        }
        let mut evicted = Vec::new();
        self.ready.retain(|key, &mut pipeline| {
            let keep = key.program_id != program_id;
            if !keep {
                evicted.push(pipeline);
            }
            keep
        });
        evicted
    }

    /// Have every unclaimed pipeline destroyed.
    fn discard_ready(&mut self) {
        let unused = self.ready.drain().map(|(_, pipeline)| pipeline);
        self.pending_destroy.extend(unused);
    }

    /// Take every unclaimed pipeline that has no active foreground `claim()` waiter.
    fn trim_unwaited(&mut self) -> Vec<vk::Pipeline> {
        let mut unused = Vec::new();
        let waiters = &self.waiters;
        self.ready.retain(|key, &mut pipeline| {
            if waiters.contains_key(key) {
                true
            } else {
                unused.push(pipeline);
                false
            }
        });
        unused
    }
}

/// Compiles compute pipelines ahead of time and hands them to the render thread.
///
/// Workers only hold on to this type, never to the `VulkanDevice` that owns it. The
/// device calls [`Self::stop`] before it destroys anything they use.
pub struct ComputePrewarmer {
    device: ash::Device,
    /// The caches that everything is compiled against.
    file: Arc<DriverPipelineCache>,
    /// Compiles on the render thread, which the workers make way for.
    foreground: Arc<ForegroundCompiles>,
    /// Limits how many background workers compile at a time across all prewarmers. Only
    /// set on small CPUs and for slow drivers.
    bg_compile_gate: Option<Arc<CompileGate>>,
    state: Mutex<PrewarmState>,
    /// Signaled when a compile finishes, a worker exits, or everything is canceled.
    changed: Condvar,
}

/// RAII guard unregistering a waiting foreground `claim()` caller on unwind.
///
/// Declared *before* the `MutexGuard<PrewarmState>` in `claim()` so on normal
/// completion it is disarmed while the lock is still held, and on panic it drops
/// *after* the mutex guard releases `state`.
struct WaiterGuard<'a> {
    prewarm: &'a ComputePrewarmer,
    key: ComputePipelineKey,
    armed: bool,
}

impl Drop for WaiterGuard<'_> {
    fn drop(&mut self) {
        if self.armed {
            let mut state = self.prewarm.state.lock();
            if state.remove_waiter(self.key) && state.ready.len() > state.max_live_programs {
                let orphaned = state.ready.remove(&self.key);
                state.pending_destroy.extend(orphaned);
            }
            drop(state);
            self.prewarm.destroy_pending(false);
        }
    }
}

/// How soon the pipeline a worker compiles is needed.
enum Urgency<'a> {
    /// The render thread is about to need it. `lowered` keeps the worker at lowered OS
    /// priority when throttling speculative storm compiles on small CPUs.
    Promoted { lowered: bool },
    /// Nobody waits for it. Holds the turn at the [`CompileGate`] on small CPUs.
    Calm(#[allow(dead_code)] Option<MutexGuard<'a, ()>>),
    /// The driver cache may already have it. It must not be compiled before that is known.
    /// `promoted` preserves storm priority if the fast cache lookup misses.
    LookUp { promoted: bool },
}

/// A running worker thread, holding the state lock except while it compiles or saves.
///
/// Signs the worker off when dropped, even by a panic, so nobody waits for it forever.
struct Worker<'a> {
    prewarm: &'a ComputePrewarmer,
    state: MutexGuard<'a, PrewarmState>,
    /// The pipeline this worker is compiling.
    compiling: Option<ComputePipelineKey>,
}

impl Drop for Worker<'_> {
    fn drop(&mut self) {
        if let Some(key) = self.compiling.take() {
            let _ = self.state.finish(key, None);
        }
        self.state.workers -= 1;
        self.prewarm.changed.notify_all();
    }
}

#[allow(clippy::significant_drop_tightening)] // `state` is held across dependent steps.
impl ComputePrewarmer {
    /// Create a prewarmer without any threads yet.
    ///
    /// At most `max_live_programs` unused pipelines are kept alive. Workers of all
    /// prewarmers sharing `bg_compile_gate` take turns compiling.
    pub fn new(
        device: ash::Device,
        file: Arc<DriverPipelineCache>,
        foreground: Arc<ForegroundCompiles>,
        max_live_programs: usize,
        bg_compile_gate: Option<Arc<CompileGate>>,
    ) -> Self {
        Self {
            device,
            file,
            foreground,
            bg_compile_gate,
            state: Mutex::new(PrewarmState::new(max_live_programs)),
            changed: Condvar::new(),
        }
    }

    /// Whether VRAM is too tight for more than one worker. Pipelines that are not kept alive
    /// (transient mode, empty `ready`, or once `ready` has reached `max_live_programs`) hardly
    /// need any, so spilled textures alone must not permanently throttle calm prewarming.
    fn is_vram_tight(&self, state: &PrewarmState) -> bool {
        let vram = self.file.vram();
        if state.max_live_programs == 0
            || state.ready.is_empty()
            || state.ready.len() >= state.max_live_programs
        {
            vram.is_tight_for_transient(Instant::now(), state.promoted > 0)
        } else {
            vram.is_tight(Instant::now())
        }
    }

    /// Number of workers that may run outside of a storm: [`worker_limit`], or as many as
    /// the [`CompileGate`] has room for. Only one while VRAM is tight.
    fn calm_worker_limit(&self, state: &PrewarmState) -> usize {
        if self.is_vram_tight(state) {
            return 1;
        }
        let target = self
            .bg_compile_gate
            .as_ref()
            .map_or(1, |gate| gate.target_workers(false));
        worker_limit(cpu_threads()).max(target)
    }

    /// Whether an allocation did not fit into VRAM lately.
    fn is_vram_exhausted(&self) -> bool {
        self.file.vram().is_exhausted(Instant::now())
    }

    /// Whether RAM is too short for more than the one worker that a storm cannot do without.
    fn is_ram_short(&self) -> bool {
        self.bg_compile_gate
            .as_ref()
            .is_some_and(|gate| !gate.has_leftover_room())
    }

    /// Number of workers that may run during a storm: [`storm_worker_limit`], or one while
    /// RAM is short and after an allocation did not fit into VRAM.
    fn storm_limit(&self, state: &PrewarmState) -> usize {
        if self.is_vram_exhausted() || self.is_ram_short() {
            return 1;
        }
        let gate = self.bg_compile_gate.as_ref();
        let is_limited = gate.is_some_and(|gate| gate.limits_storms());
        // Pipelines that are not kept alive hardly need VRAM, and with a gate, `is_ram_short`
        // knows how much RAM is left. How much there is in total does not matter then.
        let is_ram_known = state.max_live_programs == 0 && gate.is_some();
        let memory_gib = if is_ram_known {
            u64::MAX
        } else {
            host_memory_gib()
        };
        storm_worker_limit(cpu_threads(), is_limited, memory_gib)
    }

    /// Whether this host has a small CPU (`<= SMALL_CPU_THREADS` hardware threads).
    fn is_small_cpu(&self) -> bool {
        self.bg_compile_gate
            .as_deref()
            .is_some_and(CompileGate::is_small_cpu)
    }

    /// Whether speculative storm compiles should throttle to at most one lowered-priority
    /// worker: on small CPUs while the render thread is actively compiling a pipeline itself
    /// and not waiting on any background worker.
    fn should_throttle_speculative_storm(
        &self,
        state: &PrewarmState,
        foreground_busy: bool,
    ) -> bool {
        self.is_small_cpu() && foreground_busy && state.waiters.is_empty() && !state.claim_waits
    }

    /// Start workers for the promoted jobs, up to [`Self::storm_limit`]. While the render
    /// thread waits for one of them instead of compiling, another one takes its place if
    /// there is enough memory.
    fn start_storm_workers(self: &Arc<Self>, state: &mut PrewarmState) {
        if self.should_throttle_speculative_storm(state, self.foreground.is_busy()) {
            self.start_workers(state, 1);
            self.changed.notify_all();
            return;
        }
        let has_memory = !self.is_vram_exhausted() && !self.is_ram_short();
        let stand_in = usize::from(state.claim_waits && has_memory);
        let limit = self.storm_limit(state) + stand_in;
        let calm = self.workers_out_of_the_way(state);
        self.start_workers(state, limit.min(state.promoted + stand_in) + calm);
        self.changed.notify_all();
    }

    /// Workers that do not count towards [`Self::storm_limit`]: those that were compiling
    /// at a low priority when the storm began. They get next to no CPU time from then on,
    /// so counting them would leave the storm with hardly any workers.
    fn workers_out_of_the_way(&self, state: &PrewarmState) -> usize {
        if self.is_vram_exhausted() {
            return 0;
        }
        state.calm_compiles()
    }

    /// Compile `job` on a worker right away, because the game has just created the program
    /// and is about to dispatch it. Compiles of several such programs then overlap, instead
    /// of each dispatch stalling the render thread for its own.
    ///
    /// Does nothing while the shader cache is loaded: what is missing is not known before
    /// everything was looked up.
    pub fn enqueue_first_use(self: &Arc<Self>, job: ComputeJob) {
        if self.file.is_startup_lookup() {
            return;
        }
        let key = job.key;
        let mut state = self.state.lock();
        if state.push_promoted(job) {
            if self.file.can_look_up() {
                state.to_look_up.push_back(key);
            }
            state.last_stall = Some(Instant::now());
            self.start_storm_workers(&mut state);
        }
    }

    /// Compile `job` on a worker unless the driver cache has it, starting one unless
    /// [`Self::calm_worker_limit`] is reached.
    pub fn enqueue(self: &Arc<Self>, job: ComputeJob) {
        let key = job.key;
        let mut state = self.state.lock();
        if !state.push(job) {
            return;
        }
        if self.file.can_look_up() {
            state.to_look_up.push_back(key);
            // Workers that wait for enough RAM can do that meanwhile.
            self.changed.notify_all();
        }
        self.start_calm_workers(&mut state);
    }

    /// [`Self::start_workers`] up to [`Self::calm_worker_limit`].
    fn start_calm_workers(self: &Arc<Self>, state: &mut PrewarmState) {
        let limit = self.calm_worker_limit(state);
        self.start_workers(state, limit);
    }

    /// Start as many workers as there are queued jobs, up to `limit` in total.
    ///
    /// Workers keep normal scheduling priority until they take a calm background
    /// job so unprivileged Linux processes (where raising nice fails with `EPERM`)
    /// never suffer priority inversion during promoted storm compiles.
    fn start_workers(self: &Arc<Self>, state: &mut PrewarmState, limit: usize) {
        for _ in 0..state.queue.len() {
            if state.workers >= limit {
                return;
            }
            // Without a thread the jobs stay queued until their first dispatch takes
            // them over.
            if !self.start_worker(state) {
                return;
            }
        }
    }

    /// Start another worker. Returns `false` if there is no thread for it.
    fn start_worker(self: &Arc<Self>, state: &mut PrewarmState) -> bool {
        let worker = Arc::clone(self);
        let started = std::thread::Builder::new()
            .name("Ryujinx.VkCompute".to_owned())
            .stack_size(WORKER_STACK_BYTES)
            .spawn(move || worker.run())
            .is_ok();
        if started {
            if state.workers == 0 {
                state.checkpoint = CheckpointTimer::default();
            }
            state.workers += 1;
        }
        started
    }

    /// Compile `job` on the calling thread, unless another thread already has it.
    ///
    /// During the startup lookup, a pipeline that is missing from the driver cache is
    /// queued instead.
    pub fn compile_now(self: &Arc<Self>, job: &ComputeJob) {
        if !self.state.lock().begin(job.key) {
            return;
        }
        if !self.file.is_startup_lookup() {
            let pipeline = self.compile(job, false);
            self.finish(&mut self.state.lock(), job.key, pipeline);
            return;
        }
        let found = self.compile(job, true);
        let mut state = self.state.lock();
        state.found_at_startup += usize::from(found.is_some());
        self.finish_look_up(&mut state, job, found, false);
        // The lookup may have ended meanwhile, and with it the start of the workers.
        if !self.file.is_startup_lookup() {
            self.start_calm_workers(&mut state);
        }
    }

    /// Start to compile what the startup lookup did not find.
    pub(crate) fn finish_startup_lookup(self: &Arc<Self>) {
        let state = self.state.lock();
        if state.stopped {
            tracing::info!(
                kind = "compute",
                "Startup pre-warm skipped due to shutdown."
            );
            return;
        }
        tracing::info!(
            "Found {} compute pipelines in the driver cache, compiling {} missing ones in the background.",
            state.found_at_startup,
            state.queue.len()
        );
        drop(state);
        // The render thread may be the one that ends the lookup, so it does not wait for
        // those that are still at it.
        self.destroy_pending(false);
        self.start_calm_workers(&mut self.state.lock());
    }

    /// Get the pipeline for its first dispatch, waiting if it is being compiled.
    ///
    /// When a lowered-priority background worker is already compiling `key`,
    /// temporarily boosts that worker back to normal scheduling priority until
    /// `finish()` so foreground dispatches never suffer priority inversion.
    /// While `claim()` waits on an in-flight compile, `finish()` retains the
    /// resulting live handle for direct handoff even when `max_live_programs == 0`.
    ///
    /// Unless the pipeline was already compiled, the queued programs that the game first
    /// used after this one are compiled next, by up to [`Self::storm_limit`] workers.
    ///
    /// Returns `None` if nobody has started on it or it was not kept alive. The caller
    /// then compiles it and has to call [`Self::release`] afterwards.
    pub fn claim(self: &Arc<Self>, key: ComputePipelineKey) -> Option<vk::Pipeline> {
        let mut waiter = WaiterGuard {
            prewarm: self,
            key,
            armed: false,
        };
        let mut state = self.state.lock();
        if !state.compiled.contains(&key) {
            state.last_stall = Some(Instant::now());
            state.claim_waits = state.compiling.contains_key(&key);
            if state.promote_near(key.program_id, STORM_REACH) > 0 || state.promoted > 0 {
                self.start_storm_workers(&mut state);
            }
        }
        if state.compiling.contains_key(&key) {
            state.add_waiter(key);
            waiter.armed = true;
            while state.compiling.contains_key(&key) {
                if let Some(worker_tid) = state.boost_if_worker(key) {
                    let _ = os_priority::boost_to_normal(worker_tid);
                }
                self.changed.wait(&mut state);
            }
            state.remove_waiter(key);
            waiter.armed = false;
        }
        state.claim_waits = false;
        let ready = state.ready.remove(&key);
        if ready.is_none() && !state.stopped {
            state.reserve(key);
        }
        ready
    }

    /// End a claim made by a [`Self::claim`] that returned `None`. Never waits for a compile.
    pub fn release(&self, key: ComputePipelineKey) {
        self.finish_unrecorded(&mut self.state.lock(), key, None);
    }

    /// Forget a deleted program and return its unused pipelines for destruction.
    pub fn evict(&self, program_id: u64) -> Vec<vk::Pipeline> {
        self.state.lock().evict(program_id)
    }

    /// Destroy all pipelines still waiting for their first dispatch to give their VRAM
    /// back, and return how many there were. The driver cache keeps what was compiled.
    ///
    /// The device calls this when an allocation does not fit, so VRAM counts as tight for
    /// a while afterwards. This never waits for a compile. If there is one, the pipelines are
    /// destroyed once it has finished.
    pub(crate) fn trim_live_handles(&self) -> usize {
        self.file.vram().report_exhausted(Instant::now());
        let mut state = self.state.lock();
        let unused = state.trim_unwaited();
        let count = unused.len();
        state.pending_destroy.extend(unused);
        drop(state);
        self.destroy_pending(false);
        count
    }

    /// Destroy what is in `pending_destroy`, along with everything else on the device that is
    /// still to be destroyed. While another thread creates or destroys pipelines, this waits
    /// for it if `blocking` is set, and leaves them to whoever gets to it next otherwise.
    ///
    /// The caller must not hold `state` nor a lease of `file`.
    fn destroy_pending(&self, blocking: bool) {
        // Nobody else knows them: they were never handed out.
        let batch = std::mem::take(&mut self.state.lock().pending_destroy);
        self.file.queue_pipeline_destroy(batch);
        self.file.drain_pending_pipeline_destroys(blocking);
    }

    /// [`Self::destroy_pending`] after a job, unless too little has piled up during the
    /// startup lookup. Unlocks `state` meanwhile, so the outcome of the job has to be
    /// recorded completely by then.
    ///
    /// This only waits for the compiles of other threads once there is a whole batch, and
    /// never while the render thread is about to need a pipeline. This thread could not
    /// compile anything before they are done, and those at a low priority may take very long.
    fn drain_pending(&self, state: &mut MutexGuard<'_, PrewarmState>) {
        let pending = state.pending_destroy.len() + self.file.pending_pipeline_destroys();
        let is_batch = pending >= PENDING_DESTROY_BATCH;
        if pending > 0 && (is_batch || !self.file.is_startup_lookup()) {
            let blocking = is_batch && !state.is_urgent();
            MutexGuard::unlocked(state, || self.destroy_pending(blocking));
        }
    }

    /// Returns `(compiled_count, pending_count, live_workers, failed_count)` for progress reporting.
    #[must_use]
    pub(crate) fn progress(&self) -> (usize, usize, usize, u32) {
        let state = self.state.lock();
        (
            state.compiled.len(),
            state.queue.len() + state.compiling.len(),
            state.workers,
            state.failed,
        )
    }

    /// Destroys unused prewarmed compute handles without reporting VRAM exhaustion.
    pub(crate) fn trim_live_handles_quiet(&self) -> usize {
        let mut state = self.state.lock();
        let unused = state.trim_unwaited();
        let count = unused.len();
        state.pending_destroy.extend(unused);
        drop(state);
        self.destroy_pending(false);
        count
    }

    /// Resets per-title state and clears `stopped` so the prewarmer can be reused
    /// for another title in an offline batch. Call [`Self::stop`] first.
    pub(crate) fn reset_for_next_title(&self) {
        {
            let mut state = self.state.lock();
            state.queue.clear();
            state.promoted = 0;
            state.to_look_up.clear();
            state.last_stall = None;
            state.claim_waits = false;
            state.found_at_startup = 0;
            state.found_later = 0;
            state.checkpoint = CheckpointTimer::default();
            state.compiling.clear();
            state.compiled.clear();
            state.discard_ready();
            state.waiters.clear();
            state.deleted.clear();
            state.failed = 0;
            state.stopped = false;
        }
        self.destroy_pending(true);
    }

    /// Whether any worker is running, be it compiling, saving, or paused. Those that wait
    /// for enough RAM do not count, so that what is compiled by then gets saved.
    pub fn has_active_workers(&self) -> bool {
        let state = self.state.lock();
        state.workers > state.sleeping_workers
    }

    /// Drop all queued jobs, destroy pipelines that were never used, and start nothing
    /// new. Compiles that are already running go on.
    pub fn cancel(&self) {
        let mut state = self.state.lock();
        state.stopped = true;
        state.queue.clear();
        state.to_look_up.clear();
        state.promoted = 0;
        state.discard_ready();
        // Paused workers exit right away.
        self.changed.notify_all();
        drop(state);
        self.destroy_pending(false);
    }

    /// [`Self::cancel`], then wait up to `timeout` for the workers to exit.
    ///
    /// Returns `false` if a worker is still compiling. The device, its pipeline caches,
    /// and its pipeline layouts must then stay alive.
    pub fn stop(&self, timeout: Duration) -> bool {
        let deadline = Instant::now() + timeout;
        self.cancel();
        let mut state = self.state.lock();
        while state.workers > 0 {
            if self.changed.wait_until(&mut state, deadline).timed_out() {
                break;
            }
        }
        if state.workers > 0 {
            return false;
        }
        state.discard_ready();
        drop(state);
        // Others may still be stuck in a compile. The device destroys what is left once they
        // are done.
        self.destroy_pending(false);
        true
    }

    /// Worker thread: compile queued jobs until none are left.
    ///
    /// Its priority stays normal until it takes a job that nobody is about to need. Linux
    /// does not let an unprivileged thread raise it again, and the render thread would wait
    /// for a pipeline that has to share its CPU time with the guest. A worker that cannot go
    /// back is replaced by a new one once somebody needs a pipeline again.
    fn run(self: &Arc<Self>) {
        let worker_thread = WorkerThreadId::current();
        let mut lowered = false;
        let mut worker = Worker {
            prewarm: self,
            state: self.state.lock(),
            compiling: None,
        };
        loop {
            while let Some((job, urgency)) =
                self.next_job(&mut worker.state, worker_thread, lowered)
            {
                worker.compiling = Some(job.key);
                if !lowered
                    && !matches!(
                        urgency,
                        Urgency::Promoted { lowered: false } | Urgency::LookUp { promoted: true }
                    )
                {
                    ryujinx_common::system_interop::lower_current_thread_priority();
                    lowered = true;
                }
                if let Urgency::LookUp { promoted } = urgency {
                    let found =
                        MutexGuard::unlocked(&mut worker.state, || self.compile(&job, true));
                    worker.compiling = None;
                    worker.state.found_later += usize::from(found.is_some());
                    let was_boosted = self.finish_look_up(&mut worker.state, &job, found, promoted);
                    if was_boosted && lowered {
                        os_priority::restore_lowered();
                    }
                    log_found_later(&mut worker.state);
                    continue;
                }
                let pipeline = MutexGuard::unlocked(&mut worker.state, || {
                    let _turn = urgency;
                    let started = Instant::now();
                    let compiled = self.compile(&job, false);
                    let stats = self.file.stats();
                    stats.record(PsoWork::ComputeBackground, started.elapsed());
                    compiled
                });
                worker.compiling = None;
                let was_boosted = self.finish(&mut worker.state, job.key, pipeline);
                if was_boosted && lowered {
                    os_priority::restore_lowered();
                }
                // Whoever waits for the pipeline has it by now.
                MutexGuard::unlocked(&mut worker.state, trim_heap_after_compile);
                // A long queue takes the workers minutes, and so can a storm, whose pipelines
                // are just as much worth saving.
                if worker.state.checkpoint.is_due(Instant::now()) && !worker.state.stopped {
                    let done = MutexGuard::unlocked(&mut worker.state, || self.file.checkpoint());
                    let interval = self.file.save_interval();
                    worker
                        .state
                        .checkpoint
                        .restart(Instant::now(), done, interval);
                }
                // There may be room for another worker by now.
                if !worker.state.stopped && !worker.state.queue.is_empty() {
                    let busy = self.foreground.is_busy();
                    if worker.state.is_storm(Instant::now(), busy) && !self.is_vram_exhausted() {
                        self.start_storm_workers(&mut worker.state);
                    } else {
                        self.start_calm_workers(&mut worker.state);
                    }
                }
                self.pause(&mut worker.state);
            }
            // The last worker saves the wave, so the work survives a later crash.
            if worker.state.workers > 1 || worker.state.stopped || !self.file.has_unsaved() {
                break;
            }
            MutexGuard::unlocked(&mut worker.state, || self.file.save_if_due());
            if worker.state.queue.is_empty() {
                break;
            }
        }
    }

    /// Start the first queued job once the render thread is not compiling anything.
    /// Some drivers serialize compiles against the same cache, so a worker that kept
    /// going could hold up a frame for as long as its own pipeline takes.
    ///
    /// Jobs that the driver cache may already have come first, and are only looked up. The
    /// others wait until all of that is done. On small CPUs, they also wait until there is
    /// enough RAM, and for a turn at the [`CompileGate`]. The returned guard has to be
    /// dropped as soon as the job is compiled.
    ///
    /// Promoted jobs do not wait for any of that, because the render thread is about to
    /// need them, unless an allocation did not fit into VRAM lately. No more than
    /// [`Self::storm_limit`] and one for the render thread are compiled at once, though, not
    /// counting [`Self::workers_out_of_the_way`]. Workers do not take the place of the
    /// render thread while RAM is short. One whose priority was `lowered` for good leaves
    /// promoted jobs to a new one.
    ///
    /// Returns `None` for workers beyond [`Self::calm_worker_limit`] once every job has to
    /// wait, and for one that was replaced.
    fn next_job(
        self: &Arc<Self>,
        state: &mut MutexGuard<'_, PrewarmState>,
        worker_thread: Option<WorkerThreadId>,
        lowered: bool,
    ) -> Option<(ComputeJob, Urgency<'_>)> {
        loop {
            let busy = self.foreground.is_busy();
            if state.is_storm(Instant::now(), busy) && !self.is_vram_exhausted() {
                // Fast ~1 ms driver-cache lookup before starting any cold storm compile.
                if let Some(job) = state.next_promoted_look_up(worker_thread) {
                    return Some((job, Urgency::LookUp { promoted: true }));
                }
                // On small CPUs (`<= SMALL_CPU_THREADS`), when the render thread is actively
                // compiling a pipeline itself and not waiting on any background worker, cap
                // total active background compiles (including any in-flight calm compiles) to
                // at most one lowered-priority worker so 2-3 normal-priority compiler threads
                // never contend with guest CPU cores and foreground PSO compilation.
                if self.should_throttle_speculative_storm(state, busy) {
                    if state.active_worker_compiles() == 0 {
                        let job = state.next_promoted_job(worker_thread, false)?;
                        return Some((job, Urgency::Promoted { lowered: true }));
                    }
                    self.changed.wait_for(state, FOREGROUND_POLL);
                    continue;
                }
                // While foreground graphics PSO compilation is active and no render thread is
                // actively blocked in `claim()`, halve speculative storm concurrency so
                // background compute builds do not starve foreground frame submission.
                let base_limit = self.storm_limit(state);
                let storm_limit = if busy && state.waiters.is_empty() && !state.claim_waits {
                    (base_limit / 2).max(1)
                } else {
                    base_limit
                };
                let limit = storm_limit + self.workers_out_of_the_way(state);
                let is_full = state.has_storm_compile() && self.is_ram_short();
                if state.compiling.len() <= limit && !is_full {
                    let raised = lowered && worker_thread.is_some_and(os_priority::boost_to_normal);
                    if lowered && !raised && self.start_worker(state) {
                        return None;
                    }
                    let job = state.next_promoted_job(worker_thread, raised)?;
                    return Some((job, Urgency::Promoted { lowered: false }));
                }
                self.changed.wait_for(state, FOREGROUND_POLL);
                continue;
            }
            if state.queue.is_empty() || state.workers > self.calm_worker_limit(state) {
                return None;
            }
            if busy {
                self.changed.wait_for(state, FOREGROUND_POLL);
                continue;
            }
            if let Some(job) = state.next_look_up(worker_thread) {
                return Some((job, Urgency::LookUp { promoted: false }));
            }
            let Some(gate) = &self.bg_compile_gate else {
                let job = state.next_calm_job(worker_thread);
                return job.map(|job| (job, Urgency::Calm(None)));
            };
            if state.promoted == 0 && !self.has_ram_or_waited(state, gate) {
                continue;
            }
            // The job stays queued meanwhile, so a dispatch can still take it over
            // instead of waiting for the other worker too.
            let single = self.is_vram_tight(state);
            let turn = MutexGuard::unlocked(state, || gate.try_turn(FOREGROUND_POLL, single));
            if turn.is_some() && !self.foreground.is_busy() && state.to_look_up.is_empty() {
                let job = state.next_calm_job(worker_thread);
                return job.map(|job| (job, Urgency::Calm(turn)));
            }
        }
    }

    /// Whether there is enough RAM to compile what nobody is about to need. If not, this
    /// returns `false` once there is, or once there is something else to do.
    fn has_ram_or_waited(
        &self,
        state: &mut MutexGuard<'_, PrewarmState>,
        gate: &CompileGate,
    ) -> bool {
        // Dispatches need `state`, so do not hold on to it while memory is given back to
        // the OS.
        let has_room = |state: &mut MutexGuard<'_, PrewarmState>| {
            MutexGuard::unlocked(state, || gate.has_bg_ram_room())
        };
        if has_room(state) {
            return true;
        }
        state.sleeping_workers += 1;
        while !state.queue.is_empty()
            && state.to_look_up.is_empty()
            && state.promoted == 0
            && !state.stopped
        {
            self.changed.wait_for(state, ROOM_POLL);
            if has_room(state) {
                break;
            }
        }
        state.sleeping_workers -= 1;
        false
    }

    /// Leave the CPU to the game for a moment before the next job on small CPUs.
    fn pause(&self, state: &mut MutexGuard<'_, PrewarmState>) {
        if self.bg_compile_gate.is_some()
            && !state.queue.is_empty()
            && state.promoted == 0
            && !state.stopped
            && !self.foreground.is_busy()
        {
            MutexGuard::unlocked(state, || std::thread::sleep(JOB_PAUSE));
        }
    }

    /// Record the pipeline that was compiled for a job. Unlocks `state` while it destroys
    /// what is not kept. Returns whether somebody raised the priority of this thread.
    fn finish(
        &self,
        state: &mut MutexGuard<'_, PrewarmState>,
        key: ComputePipelineKey,
        pipeline: Option<vk::Pipeline>,
    ) -> bool {
        if pipeline.is_some() {
            self.file.record_program_compiled(key.program_id);
        } else if !state.stopped && !state.deleted.contains(&key.program_id) {
            state.failed = state.failed.saturating_add(1);
        }
        let was_boosted = self.finish_unrecorded(state, key, pipeline);
        self.drain_pending(state);
        was_boosted
    }

    /// Like [`Self::finish`], for a job that was only looked up. It is queued again if the
    /// driver cache does not have its pipeline, preserving storm priority when `promoted` is set.
    fn finish_look_up(
        &self,
        state: &mut MutexGuard<'_, PrewarmState>,
        job: &ComputeJob,
        found: Option<vk::Pipeline>,
        promoted: bool,
    ) -> bool {
        let missing = found.is_none() && !state.deleted.contains(&job.key.program_id);
        let was_boosted = self.finish_unrecorded(state, job.key, found);
        if missing {
            if promoted {
                state.push_promoted(job.clone());
            } else {
                state.push(job.clone());
            }
        }
        self.drain_pending(state);
        was_boosted
    }

    /// [`Self::finish`] for a pipeline that was in the driver cache already, so that
    /// there is nothing new to save. Leaves one that is not kept to
    /// [`Self::drain_pending`].
    fn finish_unrecorded(
        &self,
        state: &mut PrewarmState,
        key: ComputePipelineKey,
        pipeline: Option<vk::Pipeline>,
    ) -> bool {
        let (unused, was_boosted) = state.finish(key, pipeline);
        state.pending_destroy.extend(unused);
        self.changed.notify_all();
        was_boosted
    }

    /// Compile the pipeline of `job`, or with `only_look_up` set, get it from the driver
    /// cache if that has it.
    ///
    /// The caller must not hold `state`.
    fn compile(&self, job: &ComputeJob, only_look_up: bool) -> Option<vk::Pipeline> {
        if !job.spirv.has_stage(ShaderStage::Compute) {
            return None;
        }
        let stages = job.spirv.decompress_stages();
        let (_, bytes) = stages
            .into_iter()
            .find(|(stage, _)| *stage == ShaderStage::Compute)?;
        let words: Vec<u32> = bytes
            .chunks_exact(4)
            .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect();
        let info = vk::ShaderModuleCreateInfo::default().code(&words);
        // SAFETY: valid create info; destroyed below.
        let module = unsafe { self.device.create_shader_module(&info, None) }.ok()?;
        if crate::pipeline_cache::pre_compile_dump_enabled() {
            crate::pipeline_cache::record_pre_compile_shader_module(module, &words);
            let dump_flags = if only_look_up {
                vk::PipelineCreateFlags::FAIL_ON_PIPELINE_COMPILE_REQUIRED
            } else {
                vk::PipelineCreateFlags::empty()
            };
            crate::pipeline_cache::maybe_dump_pre_compile(
                "compute_prewarm",
                job.key.program_id,
                dump_flags,
                &[vk::PipelineShaderStageCreateInfo::default()
                    .stage(vk::ShaderStageFlags::COMPUTE)
                    .module(module)
                    .name(c"main")],
                || {
                    format!(
                        "only_look_up={only_look_up}\nsubgroup_size={:?}\nrequire_full_subgroups={}",
                        job.subgroup_size, job.require_full_subgroups
                    )
                },
            );
        }
        let create = |cache, flags| {
            create_compute_pipeline_with_flags(
                &self.device,
                cache,
                module,
                job.key.pipeline_layout,
                job.subgroup_size,
                job.require_full_subgroups,
                flags,
            )
            .ok()
        };
        let program_id = job.key.program_id;
        let pipeline = {
            let _lifecycle = self.file.pipeline_create_guard();
            if only_look_up {
                let flags = vk::PipelineCreateFlags::FAIL_ON_PIPELINE_COMPILE_REQUIRED;
                self.file.look_up(program_id, |cache| create(cache, flags))
            } else {
                self.file.create_compute_background(program_id, |cache| {
                    create(cache, vk::PipelineCreateFlags::empty())
                })
            }
        };
        // Pipelines do not refer to their module once created (Vulkan spec 10.1), and
        // dropping it right away frees the driver's copy of the SPIR-V.
        crate::pipeline_cache::forget_pre_compile_shader_module(module);
        // SAFETY: `module` is not used anymore.
        unsafe { self.device.destroy_shader_module(module, None) };
        pipeline
    }
}

/// Log how many pipelines the workers found in the driver cache once they have looked all of
/// them up.
fn log_found_later(state: &mut PrewarmState) {
    if state.found_later > 0 && state.to_look_up.is_empty() {
        tracing::info!(
            "Found {} more compute pipelines in the driver cache after startup, {} are queued.",
            std::mem::take(&mut state.found_later),
            state.queue.len()
        );
    }
}

/// A device without a GPU for tests, which can do nothing but destroy pipelines.
#[cfg(test)]
pub mod fake_device {
    use ash::vk::{self, Handle as _};
    use parking_lot::Mutex;

    /// Device and pipeline of each `vkDestroyPipeline` call.
    static DESTROYED: Mutex<Vec<(u64, u64)>> = Mutex::new(Vec::new());

    unsafe extern "system" fn destroy_pipeline(
        device: vk::Device,
        pipeline: vk::Pipeline,
        _allocator: *const vk::AllocationCallbacks<'_>,
    ) {
        DESTROYED.lock().push((device.as_raw(), pipeline.as_raw()));
    }

    /// Create a device. Tests run in parallel, so each needs an `id` of its own.
    pub fn new(id: u64) -> ash::Device {
        // SAFETY: `destroy_pipeline` has the signature of `vkDestroyPipeline`, and no
        // other function of the device is ever called.
        unsafe {
            ash::Device::load_with(
                |name| {
                    if name == c"vkDestroyPipeline" {
                        destroy_pipeline as *const std::ffi::c_void
                    } else {
                        std::ptr::null()
                    }
                },
                vk::Device::from_raw(id),
            )
        }
    }

    /// Pipelines destroyed on the device `id`, sorted.
    pub fn destroyed(id: u64) -> Vec<u64> {
        let calls = DESTROYED.lock();
        let own = calls.iter().filter(|(device, _)| *device == id);
        let mut pipelines: Vec<_> = own.map(|&(_, pipeline)| pipeline).collect();
        drop(calls);
        pipelines.sort_unstable();
        pipelines
    }
}

/// A device without a GPU for tests, whose driver aborts if a pipeline is destroyed while
/// others are created or destroyed.
#[cfg(test)]
pub mod touchy_device {
    use std::collections::HashSet;
    use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
    use std::time::Duration;

    use ash::vk::{self, Handle as _};
    use parking_lot::Mutex;

    /// What the driver of a device knows.
    #[derive(Default)]
    pub struct Driver {
        active_creates: AtomicUsize,
        active_destroys: AtomicUsize,
        max_active_creates: AtomicUsize,
        active_graphics: AtomicUsize,
        max_active_graphics: AtomicUsize,
        /// Caches that something is being compiled against.
        busy_caches: Mutex<HashSet<u64>>,
        has_shared_cache: AtomicBool,
        created: AtomicU64,
        /// Pipelines that were not destroyed.
        live: Mutex<HashSet<u64>>,
    }

    impl Driver {
        /// The driver of a device from [`new`].
        fn of(device: vk::Device) -> &'static Self {
            let address = usize::try_from(device.as_raw()).expect("an address");
            // SAFETY: `new` made the handle from a driver that lives forever.
            unsafe { &*std::ptr::with_exposed_provenance(address) }
        }

        /// Create a pipeline, or only look it up if `flags` say so. The cache has those with an
        /// even `layout`, and everything `is_common`.
        fn create(
            &self,
            layout: vk::PipelineLayout,
            is_common: bool,
            flags: vk::PipelineCreateFlags,
        ) -> Result<vk::Pipeline, vk::Result> {
            let active = self.active_creates.fetch_add(1, Ordering::SeqCst) + 1;
            self.max_active_creates.fetch_max(active, Ordering::SeqCst);
            assert_eq!(self.active_destroys.load(Ordering::SeqCst), 0);
            std::thread::sleep(Duration::from_micros(200));
            let look_up = vk::PipelineCreateFlags::FAIL_ON_PIPELINE_COMPILE_REQUIRED;
            let is_cached = is_common || layout.as_raw() % 2 == 0;
            let created = if is_cached || !flags.contains(look_up) {
                let pipeline = self.created.fetch_add(1, Ordering::SeqCst) + 1;
                self.live.lock().insert(pipeline);
                Ok(vk::Pipeline::from_raw(pipeline))
            } else {
                Err(vk::Result::PIPELINE_COMPILE_REQUIRED)
            };
            self.active_creates.fetch_sub(1, Ordering::SeqCst);
            created
        }

        /// Have `create` use `cache`, and note if somebody else does so.
        fn with_cache<T>(&self, cache: vk::PipelineCache, create: impl FnOnce() -> T) -> T {
            let is_first = self.busy_caches.lock().insert(cache.as_raw());
            if !is_first && cache != vk::PipelineCache::null() {
                self.has_shared_cache.store(true, Ordering::SeqCst);
            }
            let created = create();
            self.busy_caches.lock().remove(&cache.as_raw());
            created
        }

        fn destroy(&self, pipeline: vk::Pipeline) {
            let active = self.active_destroys.fetch_add(1, Ordering::SeqCst) + 1;
            assert_eq!(active, 1, "two are destroyed at once");
            assert_eq!(self.active_creates.load(Ordering::SeqCst), 0);
            std::thread::sleep(Duration::from_micros(20));
            assert_eq!(self.active_creates.load(Ordering::SeqCst), 0);
            assert!(self.live.lock().remove(&pipeline.as_raw()), "live");
            self.active_destroys.fetch_sub(1, Ordering::SeqCst);
        }

        /// Most pipelines that were created at once.
        pub fn max_active_creates(&self) -> usize {
            self.max_active_creates.load(Ordering::SeqCst)
        }

        /// Most graphics pipelines that were created at once.
        pub fn max_active_graphics(&self) -> usize {
            self.max_active_graphics.load(Ordering::SeqCst)
        }

        /// Whether a cache was ever used for two pipelines at once.
        pub fn has_shared_cache(&self) -> bool {
            self.has_shared_cache.load(Ordering::SeqCst)
        }

        /// Number of pipelines created so far.
        pub fn created(&self) -> u64 {
            self.created.load(Ordering::SeqCst)
        }

        /// Number of pipelines that were not destroyed.
        pub fn live(&self) -> usize {
            self.live.lock().len()
        }
    }

    unsafe extern "system" fn create_shader_module(
        _device: vk::Device,
        _info: *const vk::ShaderModuleCreateInfo<'_>,
        _allocator: *const vk::AllocationCallbacks<'_>,
        module: *mut vk::ShaderModule,
    ) -> vk::Result {
        // SAFETY: the caller wants the module there.
        unsafe { module.write(vk::ShaderModule::from_raw(1)) };
        vk::Result::SUCCESS
    }

    unsafe extern "system" fn destroy_shader_module(
        _device: vk::Device,
        _module: vk::ShaderModule,
        _allocator: *const vk::AllocationCallbacks<'_>,
    ) {
    }

    /// Hand what was created to the caller of a Vulkan function.
    ///
    /// # Safety
    ///
    /// `pipelines` has to be valid for a write.
    unsafe fn hand_over(
        created: Result<vk::Pipeline, vk::Result>,
        pipelines: *mut vk::Pipeline,
    ) -> vk::Result {
        // SAFETY: see above.
        unsafe { pipelines.write(created.unwrap_or_default()) };
        created.err().unwrap_or(vk::Result::SUCCESS)
    }

    unsafe extern "system" fn create_graphics_pipelines(
        device: vk::Device,
        cache: vk::PipelineCache,
        count: u32,
        infos: *const vk::GraphicsPipelineCreateInfo<'_>,
        _allocator: *const vk::AllocationCallbacks<'_>,
        pipelines: *mut vk::Pipeline,
    ) -> vk::Result {
        assert_eq!(count, 1);
        // SAFETY: there is one valid create info, with at least one stage.
        let (info, stage) = unsafe { (&*infos, (*(*infos).p_stages).stage) };
        let is_common = stage != vk::ShaderStageFlags::FRAGMENT;
        let driver = Driver::of(device);
        let active = driver.active_graphics.fetch_add(1, Ordering::SeqCst) + 1;
        let max = &driver.max_active_graphics;
        max.fetch_max(active, Ordering::SeqCst);
        let created =
            driver.with_cache(cache, || driver.create(info.layout, is_common, info.flags));
        driver.active_graphics.fetch_sub(1, Ordering::SeqCst);
        // SAFETY: the caller wants the only pipeline there.
        unsafe { hand_over(created, pipelines) }
    }

    unsafe extern "system" fn create_compute_pipelines(
        device: vk::Device,
        cache: vk::PipelineCache,
        count: u32,
        infos: *const vk::ComputePipelineCreateInfo<'_>,
        _allocator: *const vk::AllocationCallbacks<'_>,
        pipelines: *mut vk::Pipeline,
    ) -> vk::Result {
        assert_eq!(count, 1);
        // SAFETY: there is one valid create info.
        let info = unsafe { &*infos };
        let driver = Driver::of(device);
        let created = driver.with_cache(cache, || driver.create(info.layout, false, info.flags));
        // SAFETY: the caller wants the only pipeline there.
        unsafe { hand_over(created, pipelines) }
    }

    unsafe extern "system" fn destroy_pipeline(
        device: vk::Device,
        pipeline: vk::Pipeline,
        _allocator: *const vk::AllocationCallbacks<'_>,
    ) {
        Driver::of(device).destroy(pipeline);
    }

    /// Create a device with a driver of its own, which is never freed.
    pub fn new() -> (ash::Device, &'static Driver) {
        let driver: &'static Driver = Box::leak(Box::default());
        let handle = vk::Device::from_raw(std::ptr::from_ref(driver).expose_provenance() as u64);
        // SAFETY: each function has the signature of what it stands for, and no other
        // function of the device is ever called.
        let device = unsafe {
            ash::Device::load_with(
                |name| match name.to_bytes() {
                    b"vkCreateShaderModule" => create_shader_module as *const _,
                    b"vkDestroyShaderModule" => destroy_shader_module as *const _,
                    b"vkCreateGraphicsPipelines" => create_graphics_pipelines as *const _,
                    b"vkCreateComputePipelines" => create_compute_pipelines as *const _,
                    b"vkDestroyPipeline" => destroy_pipeline as *const _,
                    _ => std::ptr::null(),
                },
                handle,
            )
        };
        (device, driver)
    }
}

/// Compute shaders for tests that must not be in any cache of the driver yet.
#[cfg(test)]
#[allow(clippy::cast_possible_truncation)]
pub mod test_shaders {
    use std::sync::atomic::{AtomicU32, Ordering};

    use ash::vk;
    use ryujinx_graphics_gal::ShaderStage;

    use super::ComputeJob;
    use crate::pipeline_cache::ComputePipelineKey;

    /// A number no other shader of this or any earlier test run was made from.
    fn unique_seed() -> u32 {
        static NEXT: AtomicU32 = AtomicU32::new(0);
        let time = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map_or(0, |time| {
                time.subsec_nanos() ^ (time.as_secs() as u32) << 12
            });
        time.wrapping_add(NEXT.fetch_add(0x9e37_79b9, Ordering::Relaxed))
    }

    /// SPIR-V of a new compute shader that hashes the buffer at set 0, binding 0. The
    /// driver takes longer to compile it with more `rounds`.
    pub fn unique_spirv(rounds: u32) -> Vec<u32> {
        fn op(words: &mut Vec<u32>, opcode: u32, operands: &[u32]) {
            words.push(((operands.len() as u32 + 1) << 16) | opcode);
            words.extend_from_slice(operands);
        }
        const VOID: u32 = 1;
        const FN: u32 = 2;
        const U32: u32 = 3;
        const VEC3: u32 = 4;
        const PTR_VEC3: u32 = 5;
        const GID: u32 = 6;
        const ARRAY: u32 = 7;
        const BLOCK: u32 = 8;
        const PTR_BLOCK: u32 = 9;
        const BUFFER: u32 = 10;
        const PTR_ELEMENT: u32 = 11;
        const MAIN: u32 = 12;
        const ENTRY: u32 = 13;
        const PTR_INPUT: u32 = 14;
        const ZERO: u32 = 15;
        const MASK: u32 = 16;
        const FIRST_CONSTANT: u32 = 17;
        let first_result = FIRST_CONSTANT + rounds;
        let bound = first_result + 2 + rounds * 6 + 1;

        let mut w = vec![0x0723_0203, 0x0001_0300, 0, bound, 0];
        op(&mut w, 17, &[1]); // OpCapability Shader
        op(&mut w, 14, &[0, 1]); // OpMemoryModel Logical GLSL450
        op(&mut w, 15, &[5, MAIN, u32::from_le_bytes(*b"main"), 0, GID]);
        op(&mut w, 16, &[MAIN, 17, 64, 1, 1]); // LocalSize
        op(&mut w, 71, &[GID, 11, 28]); // BuiltIn GlobalInvocationId
        op(&mut w, 71, &[ARRAY, 6, 4]); // ArrayStride
        op(&mut w, 72, &[BLOCK, 0, 35, 0]); // Offset
        op(&mut w, 71, &[BLOCK, 2]);
        op(&mut w, 71, &[BUFFER, 34, 0]); // DescriptorSet
        op(&mut w, 71, &[BUFFER, 33, 0]); // Binding
        op(&mut w, 19, &[VOID]);
        op(&mut w, 33, &[FN, VOID]);
        op(&mut w, 21, &[U32, 32, 0]);
        op(&mut w, 23, &[VEC3, U32, 3]);
        op(&mut w, 32, &[PTR_VEC3, 1, VEC3]);
        op(&mut w, 32, &[PTR_INPUT, 1, U32]);
        op(&mut w, 29, &[ARRAY, U32]);
        op(&mut w, 30, &[BLOCK, ARRAY]);
        op(&mut w, 32, &[PTR_BLOCK, 12, BLOCK]);
        op(&mut w, 32, &[PTR_ELEMENT, 12, U32]);
        op(&mut w, 43, &[U32, ZERO, 0]);
        op(&mut w, 43, &[U32, MASK, 1023]);
        let mut constant = unique_seed();
        for round in 0..rounds {
            constant = constant.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            op(&mut w, 43, &[U32, FIRST_CONSTANT + round, constant | 1]);
        }
        op(&mut w, 59, &[PTR_VEC3, GID, 1]);
        op(&mut w, 59, &[PTR_BLOCK, BUFFER, 12]);
        op(&mut w, 54, &[VOID, MAIN, 0, FN]);
        op(&mut w, 248, &[ENTRY]);
        op(&mut w, 65, &[PTR_INPUT, first_result, GID, ZERO]);
        op(&mut w, 61, &[U32, first_result + 1, first_result]);
        let mut value = first_result + 1;
        for round in 0..rounds {
            // value = (value * constant + buffer[value & 1023]) ^ (value >> constant % 32)
            let r = value + 1;
            op(&mut w, 199, &[U32, r, value, MASK]);
            op(&mut w, 65, &[PTR_ELEMENT, r + 1, BUFFER, ZERO, r]);
            op(&mut w, 61, &[U32, r + 2, r + 1]);
            op(&mut w, 132, &[U32, r + 3, value, FIRST_CONSTANT + round]);
            op(&mut w, 128, &[U32, r + 4, r + 3, r + 2]);
            op(&mut w, 198, &[U32, r + 5, r + 4, value]);
            value = r + 5;
        }
        op(&mut w, 65, &[PTR_ELEMENT, value + 1, BUFFER, ZERO, ZERO]);
        op(&mut w, 62, &[value + 1, value]);
        op(&mut w, 253, &[]);
        op(&mut w, 56, &[]);
        w
    }

    /// Layout for the shaders of this module.
    pub struct Layout<'a> {
        device: &'a ash::Device,
        set: vk::DescriptorSetLayout,
        pub pipeline: vk::PipelineLayout,
    }

    impl<'a> Layout<'a> {
        pub fn new(device: &'a ash::Device) -> Self {
            let bindings = [vk::DescriptorSetLayoutBinding::default()
                .binding(0)
                .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                .descriptor_count(1)
                .stage_flags(vk::ShaderStageFlags::COMPUTE)];
            let set_info = vk::DescriptorSetLayoutCreateInfo::default().bindings(&bindings);
            // SAFETY: valid create infos; destroyed when dropped.
            unsafe {
                let set = device
                    .create_descriptor_set_layout(&set_info, None)
                    .expect("set layout");
                let sets = [set];
                let info = vk::PipelineLayoutCreateInfo::default().set_layouts(&sets);
                let pipeline = device
                    .create_pipeline_layout(&info, None)
                    .expect("pipeline layout");
                Self {
                    device,
                    set,
                    pipeline,
                }
            }
        }

        /// A job for a new shader, see [`unique_spirv`].
        pub fn job(&self, program_id: u64, rounds: u32) -> ComputeJob {
            let words = unique_spirv(rounds);
            let bytes = words.iter().flat_map(|word| word.to_le_bytes()).collect();
            ComputeJob {
                key: ComputePipelineKey {
                    program_id,
                    pipeline_layout: self.pipeline,
                },
                spirv: crate::program::CompressedSpirv::from_stages(&[(
                    ShaderStage::Compute,
                    bytes,
                )]),
                subgroup_size: None,
                require_full_subgroups: false,
            }
        }
    }

    impl Drop for Layout<'_> {
        fn drop(&mut self) {
            // SAFETY: tests stop their workers before they drop the layout.
            unsafe {
                self.device.destroy_pipeline_layout(self.pipeline, None);
                self.device.destroy_descriptor_set_layout(self.set, None);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::time::{Duration, Instant};

    use ash::vk::{self, Handle as _};
    use parking_lot::{Mutex, MutexGuard};
    use ryujinx_graphics_gal::ShaderStage;

    use super::{
        ComputeJob, ComputePrewarmer, PENDING_DESTROY_BATCH, PrewarmState, STORM_REACH,
        STORM_TIMEOUT, Urgency, Worker, cpu_threads, fake_device, host_memory_gib,
        storm_worker_limit, test_shaders, touchy_device, worker_limit,
    };
    use crate::compile_gate::CompileGate;
    use crate::device::{ForegroundCompiles, VulkanDevice};
    use crate::driver_cache::DriverPipelineCache;
    use crate::pipeline_cache::ComputePipelineKey;

    fn key(program_id: u64) -> ComputePipelineKey {
        ComputePipelineKey {
            program_id,
            pipeline_layout: vk::PipelineLayout::null(),
        }
    }

    fn job(program_id: u64) -> ComputeJob {
        ComputeJob {
            key: key(program_id),
            spirv: crate::program::CompressedSpirv::empty(),
            subgroup_size: None,
            require_full_subgroups: false,
        }
    }

    fn pipeline(raw: u64) -> vk::Pipeline {
        vk::Pipeline::from_raw(raw)
    }

    #[test]
    fn each_pipeline_is_compiled_once() {
        let mut state = PrewarmState::new(8);
        assert!(state.push(job(1)));
        assert!(!state.push(job(1)), "already queued");
        assert!(state.push(job(2)));

        // Another thread takes over 2 before a worker gets to it.
        assert!(state.begin(key(2)));
        assert_eq!(state.next_job(None).map(|job| job.key), Some(key(1)));
        assert!(state.next_job(None).is_none());
        assert!(!state.begin(key(1)), "a worker has it");
        assert!(!state.push(job(1)));

        assert_eq!(state.finish(key(1), Some(pipeline(10))), (None, false));
        assert!(!state.begin(key(1)), "compiled");
        // A failed compile may be tried again.
        assert_eq!(state.finish(key(2), None), (None, false));
        assert!(state.begin(key(2)));
    }

    #[test]
    fn deleted_programs_leave_nothing_behind() {
        let mut state = PrewarmState::new(8);
        for id in 1..=3 {
            assert!(state.push(job(id)));
        }
        assert_eq!(state.next_job(None).map(|job| job.key), Some(key(1)));
        assert_eq!(state.next_job(None).map(|job| job.key), Some(key(2)));
        assert_eq!(state.finish(key(1), Some(pipeline(10))), (None, false));

        assert_eq!(state.evict(1), [pipeline(10)], "compiled");
        assert!(state.evict(2).is_empty(), "still compiling");
        assert!(state.evict(3).is_empty(), "still queued");
        assert_eq!(
            state.finish(key(2), Some(pipeline(20))),
            (Some(pipeline(20)), false)
        );
        assert!(state.queue.is_empty() && state.ready.is_empty() && state.deleted.is_empty());
        assert!(state.compiled.is_empty());
    }

    /// Record `raw` as the pipeline just compiled for `program_id`.
    fn finish_fake(prewarm: &ComputePrewarmer, program_id: u64, raw: u64) {
        assert!(prewarm.state.lock().begin(key(program_id)));
        let compiled = Some(pipeline(raw));
        prewarm.finish(&mut prewarm.state.lock(), key(program_id), compiled);
    }

    #[test]
    fn a_cap_of_zero_destroys_pipelines_at_once_without_recompiling() {
        const DEVICE: u64 = 0xc001;
        let prewarm = capped_prewarmer(DEVICE, &Arc::default(), 0, None);
        finish_fake(&prewarm, 1, 10);
        assert_eq!(fake_device::destroyed(DEVICE), [10]);
        assert!(prewarm.state.lock().compiled.contains(&key(1)));
        assert!(!prewarm.state.lock().begin(key(1)), "compiled");
        assert!(!prewarm.state.lock().push(job(1)), "compiled");

        // The first dispatch still gets to compile it, and others wait for that.
        assert!(prewarm.claim(key(1)).is_none());
        assert!(prewarm.state.lock().compiling.contains_key(&key(1)));
        prewarm.release(key(1));
        assert!(prewarm.state.lock().compiling.is_empty());

        // A deleted program is forgotten, so its id may be compiled again.
        assert_eq!(prewarm.evict(1), [] as [vk::Pipeline; 0]);
        assert!(prewarm.state.lock().push(job(1)));
    }

    #[test]
    fn pipelines_beyond_the_cap_are_destroyed() {
        const DEVICE: u64 = 0xc002;
        let prewarm = capped_prewarmer(DEVICE, &Arc::default(), 2, None);
        for id in 1..=3 {
            finish_fake(&prewarm, id, id * 10);
        }
        assert_eq!(fake_device::destroyed(DEVICE), [30]);
        assert_eq!(prewarm.claim(key(1)), Some(pipeline(10)));
        finish_fake(&prewarm, 4, 40);
        assert_eq!(fake_device::destroyed(DEVICE), [30], "room for one again");
    }

    #[test]
    fn trimming_destroys_unclaimed_pipelines_but_keeps_them_compiled() {
        const DEVICE: u64 = 0xc003;
        let prewarm = capped_prewarmer(DEVICE, &Arc::default(), 8, None);
        for id in 1..=3 {
            finish_fake(&prewarm, id, id * 10);
        }
        assert_eq!(prewarm.claim(key(1)), Some(pipeline(10)));
        assert_eq!(prewarm.trim_live_handles(), 2);
        assert_eq!(fake_device::destroyed(DEVICE), [20, 30]);
        assert_eq!(prewarm.trim_live_handles(), 0);
        for id in 1..=3 {
            assert!(!prewarm.state.lock().push(job(id)), "still compiled");
        }
    }

    #[test]
    fn the_render_thread_never_waits_until_pipelines_can_be_destroyed() {
        const DEVICE: u64 = 0xc016;
        const BATCH: u64 = PENDING_DESTROY_BATCH as u64;
        let prewarm = capped_prewarmer(DEVICE, &Arc::default(), 0, None);
        let pending = || prewarm.file.pending_pipeline_destroys() as u64;
        // Another thread compiles something all the while, so waiting would hang here.
        let creating = prewarm.file.pipeline_create_guard();
        for id in 1..BATCH {
            finish_fake(&prewarm, id, id);
        }
        assert_eq!(pending(), BATCH - 1);
        assert_eq!(prewarm.trim_live_handles(), 0);

        // Neither does a worker wait in a storm, no matter how many there are.
        assert!(prewarm.state.lock().push_promoted(job(500)));
        for id in BATCH..=BATCH + 5 {
            finish_fake(&prewarm, id, id);
        }
        assert_eq!(pending(), BATCH + 5);
        assert!(prewarm.claim(key(1)).is_none());
        prewarm.state.lock().remove_queued(|_| true);
        assert!(!prewarm.state.lock().is_urgent());
        prewarm.release(key(1));
        prewarm.cancel();
        assert_eq!(fake_device::destroyed(DEVICE), [] as [u64; 0]);

        drop(creating);
        assert!(prewarm.stop(Duration::from_secs(20)));
        let all: Vec<_> = (1..=BATCH + 5).collect();
        assert_eq!(fake_device::destroyed(DEVICE), all);
    }

    #[test]
    fn the_startup_lookup_destroys_in_batches() {
        const DEVICE: u64 = 0xc017;
        const BATCH: u64 = PENDING_DESTROY_BATCH as u64;
        let prewarm = capped_prewarmer(DEVICE, &Arc::default(), 0, None);
        prewarm.file.begin_startup_lookup();
        for id in 1..BATCH {
            finish_fake(&prewarm, id, id);
        }
        assert_eq!(fake_device::destroyed(DEVICE), [] as [u64; 0]);
        finish_fake(&prewarm, BATCH, BATCH);
        let batch: Vec<_> = (1..=BATCH).collect();
        assert_eq!(fake_device::destroyed(DEVICE), batch);

        // The rest does not outlive the lookup.
        finish_fake(&prewarm, BATCH + 1, BATCH + 1);
        assert_eq!(fake_device::destroyed(DEVICE), batch);
        assert!(prewarm.file.finish_startup_lookup());
        prewarm.finish_startup_lookup();
        let all: Vec<_> = (1..=BATCH + 1).collect();
        assert_eq!(fake_device::destroyed(DEVICE), all);
    }

    #[test]
    fn pipelines_are_never_created_and_destroyed_at_once() {
        const THREADS: u64 = 4;
        const JOBS: u64 = 120;
        let (device, driver) = touchy_device::new();
        let cache = vk::PipelineCache::null();
        let file = Arc::new(DriverPipelineCache::with_single(device.clone(), cache));
        let foreground = Arc::default();
        let prewarm = Arc::new(ComputePrewarmer::new(device, file, foreground, 8, None));
        prewarm.file.begin_startup_lookup();
        std::thread::scope(|scope| {
            for thread in 0..THREADS {
                let prewarm = &prewarm;
                scope.spawn(move || {
                    for index in 0..JOBS {
                        // The others are still at it, and go on to compile.
                        if thread == 0 && index == JOBS / 2 {
                            assert!(prewarm.file.finish_startup_lookup());
                            prewarm.finish_startup_lookup();
                        }
                        let program_id = 1 + index * THREADS + thread;
                        let mut job = job(program_id);
                        job.key.pipeline_layout = vk::PipelineLayout::from_raw(program_id);
                        job.spirv = crate::program::CompressedSpirv::from_stages(&[(
                            ShaderStage::Compute,
                            vec![0; 20],
                        )]);
                        prewarm.compile_now(&job);
                        if index % 3 == thread % 3 {
                            prewarm.trim_live_handles();
                        }
                    }
                });
            }
        });
        wait_until("the workers finish", || prewarm.state.lock().workers == 0);
        assert!(prewarm.state.lock().queue.is_empty());
        assert!(prewarm.stop(Duration::from_secs(30)));
        assert_eq!(driver.created(), THREADS * JOBS);
        assert!(driver.max_active_creates() > 1, "still in parallel");
        assert_eq!(driver.live(), 0, "none leaked");
    }

    #[test]
    fn a_dispatch_does_not_wait_for_the_turn_of_a_worker() {
        let gate = Arc::new(CompileGate::with_room(|| false));
        let prewarm = capped_prewarmer(0xc004, &Arc::default(), 8, Some(Arc::clone(&gate)));
        let turn = gate.lock();
        for id in 1..=3 {
            prewarm.enqueue(job(id));
        }
        std::thread::sleep(Duration::from_millis(60));
        assert_eq!(prewarm.state.lock().queue.len(), 3, "nothing started");
        // No program was first used after this one, so it does not start a storm.
        assert!(prewarm.claim(key(3)).is_none());
        prewarm.release(key(3));
        assert_eq!(prewarm.state.lock().queue.len(), 2);

        drop(turn);
        let deadline = Instant::now() + Duration::from_secs(30);
        while prewarm.has_active_workers() {
            assert!(Instant::now() < deadline, "workers resume");
            std::thread::sleep(Duration::from_millis(5));
        }
        assert!(prewarm.state.lock().queue.is_empty());
        assert!(!gate.is_locked(), "given back");

        // Waiting for a turn does not keep a worker from stopping.
        let turn = gate.lock();
        prewarm.enqueue(job(4));
        assert!(prewarm.stop(Duration::from_secs(5)));
        drop(turn);
    }

    #[test]
    fn claim_boosts_waiting_worker_priority_until_finish() {
        use super::os_priority::WorkerThreadId;

        let prewarm = prewarmer(&Arc::new(ForegroundCompiles::default()));
        let k = key(42);
        let entered = Arc::new((parking_lot::Mutex::new(false), parking_lot::Condvar::new()));
        let release = Arc::new((parking_lot::Mutex::new(false), parking_lot::Condvar::new()));

        let worker_prewarm = Arc::clone(&prewarm);
        let worker_entered = Arc::clone(&entered);
        let worker_release = Arc::clone(&release);
        let handle = std::thread::spawn(move || {
            let tid = WorkerThreadId::current();
            ryujinx_common::system_interop::lower_current_thread_priority();
            {
                let mut state = worker_prewarm.state.lock();
                assert!(state.push(job(42)));
                let _ = state.next_job(tid);
            }
            {
                let mut guard = worker_entered.0.lock();
                *guard = true;
                drop(guard);
                worker_entered.1.notify_all();
            }
            {
                let mut guard = worker_release.0.lock();
                while !*guard {
                    worker_release.1.wait(&mut guard);
                }
            }
            #[cfg(windows)]
            let boosted_prio = {
                #[link(name = "kernel32")]
                unsafe extern "system" {
                    fn GetCurrentThread() -> *mut core::ffi::c_void;
                    fn GetThreadPriority(h_thread: *mut core::ffi::c_void) -> i32;
                }
                // SAFETY: `GetCurrentThread` returns a valid pseudo-handle.
                unsafe { GetThreadPriority(GetCurrentThread()) }
            };
            let was_boosted = worker_prewarm.finish(&mut worker_prewarm.state.lock(), k, None);
            if was_boosted {
                super::os_priority::restore_lowered();
            }
            #[cfg(windows)]
            let restored_prio = {
                #[link(name = "kernel32")]
                unsafe extern "system" {
                    fn GetCurrentThread() -> *mut core::ffi::c_void;
                    fn GetThreadPriority(h_thread: *mut core::ffi::c_void) -> i32;
                }
                // SAFETY: `GetCurrentThread` returns a valid pseudo-handle.
                unsafe { GetThreadPriority(GetCurrentThread()) }
            };
            #[cfg(windows)]
            {
                assert_eq!(
                    boosted_prio, 0,
                    "worker must be boosted to NORMAL while claimed"
                );
                assert_eq!(
                    restored_prio, -1,
                    "worker must restore BELOW_NORMAL after finish()"
                );
            }
            was_boosted
        });

        {
            let mut guard = entered.0.lock();
            while !*guard {
                entered.1.wait(&mut guard);
            }
        }

        let claimer_prewarm = Arc::clone(&prewarm);
        let claimer = std::thread::spawn(move || {
            let res = claimer_prewarm.claim(k);
            if res.is_none() {
                claimer_prewarm.release(k);
            }
        });

        let deadline = Instant::now() + Duration::from_secs(5);
        while Instant::now() < deadline {
            let boosted = prewarm
                .state
                .lock()
                .compiling
                .get(&k)
                .is_some_and(|e| e.boosted);
            if boosted || WorkerThreadId::current().is_none() {
                break;
            }
            std::thread::sleep(Duration::from_millis(2));
        }
        {
            let mut guard = release.0.lock();
            *guard = true;
            drop(guard);
            release.1.notify_all();
        }
        let was_boosted = handle.join().expect("worker join");
        claimer.join().expect("claimer join");
        if WorkerThreadId::current().is_some() {
            assert!(was_boosted, "foreground claim must mark worker boosted");
        }
    }

    /// A prewarmer without a GPU. Its device can only destroy pipelines, which is enough
    /// for jobs from [`job`] because they fail for lack of a compute stage.
    fn capped_prewarmer(
        device_id: u64,
        foreground: &Arc<ForegroundCompiles>,
        max_live_programs: usize,
        bg_compile_gate: Option<Arc<CompileGate>>,
    ) -> Arc<ComputePrewarmer> {
        let device = fake_device::new(device_id);
        let cache = vk::PipelineCache::null();
        let file = Arc::new(DriverPipelineCache::with_single(device.clone(), cache));
        Arc::new(ComputePrewarmer::new(
            device,
            file,
            Arc::clone(foreground),
            max_live_programs,
            bg_compile_gate,
        ))
    }

    fn prewarmer(foreground: &Arc<ForegroundCompiles>) -> Arc<ComputePrewarmer> {
        capped_prewarmer(0xc000, foreground, 8, None)
    }

    #[test]
    fn few_workers_run_during_gameplay() {
        assert_eq!([1, 6, 8].map(worker_limit), [1; 3]);
        assert_eq!([9, 16, 64].map(worker_limit), [2; 3]);
    }

    #[test]
    fn storm_workers_are_capped_by_cpu_vram_and_ram() {
        let limits = |small_vram, memory_gib| {
            [1, 2, 3, 4, 6, 8, 16, 64]
                .map(|threads| storm_worker_limit(threads, small_vram, memory_gib))
        };
        let large = [2, 2, 2, 2, 4, 4, 4, 4];
        assert_eq!(limits(false, 31), large);
        assert_eq!(limits(false, 21), large);

        let low = [2; 8];
        assert_eq!(limits(true, 15), low, "4 GiB GPU and 16 GiB nominal");
        assert_eq!(limits(true, 128), low, "4 GiB GPU");
        assert_eq!(limits(false, 15), low, "16 GiB nominal");
        assert_eq!(limits(false, 20), low);
        assert_eq!(limits(false, 0), low, "unknown");
    }

    #[test]
    fn gpus_that_keep_no_pipelines_get_the_small_vram_storm_limit() {
        let small = capped_prewarmer(0xc007, &Arc::default(), 0, None);
        assert_eq!(
            small.storm_limit(&small.state.lock()),
            storm_worker_limit(cpu_threads(), false, host_memory_gib())
        );
        let large = capped_prewarmer(0xc008, &Arc::default(), 8, None);
        assert_eq!(
            large.storm_limit(&large.state.lock()),
            storm_worker_limit(cpu_threads(), false, host_memory_gib())
        );
        // With a live RAM gate and `max_live_programs == 0`, `is_ram_known` unlocks
        // the full storm cap while RAM remains available.
        let gated_small = capped_prewarmer(0xc00a, &Arc::default(), 0, Some(gate_with_ram()));
        assert_eq!(
            gated_small.storm_limit(&gated_small.state.lock()),
            storm_worker_limit(cpu_threads(), false, u64::MAX)
        );
    }

    #[test]
    fn slow_drivers_get_the_small_vram_storm_limit() {
        for (gate, is_limited) in [
            (CompileGate::new(), false),
            (CompileGate::for_slow_compiler(), true),
        ] {
            // The machine that runs this may be short of RAM.
            let expected = if gate.has_leftover_room() {
                storm_worker_limit(cpu_threads(), is_limited, host_memory_gib())
            } else {
                1
            };
            let prewarm = capped_prewarmer(0xc009, &Arc::default(), 8, Some(Arc::new(gate)));
            assert_eq!(prewarm.storm_limit(&prewarm.state.lock()), expected);
        }
    }

    fn queued(state: &PrewarmState) -> Vec<u64> {
        state.queue.iter().map(|job| job.key.program_id).collect()
    }

    #[test]
    fn jobs_are_queued_in_first_use_order() {
        let mut state = PrewarmState::new(0);
        for id in [70, 10, 300, 50, 200] {
            assert!(state.push(job(id)));
        }
        assert_eq!(queued(&state), [10, 50, 70, 200, 300]);
        // Promoted jobs stay in front of those that are queued later.
        assert_eq!(state.promote_near(150, 64), 1);
        assert!(state.push(job(20)));
        assert_eq!(queued(&state), [200, 10, 20, 50, 70, 300]);
        assert_eq!(state.promoted, 1);
    }

    #[test]
    fn programs_after_a_stalled_one_are_promoted() {
        let mut state = PrewarmState::new(0);
        for id in [10, 90, 100, 101, 130, 164, 165, 170, 300] {
            assert!(state.push(job(id)));
        }
        assert_eq!(state.promote_near(100, 64), 3);
        assert_eq!(state.promoted, 3);
        assert_eq!(
            queued(&state),
            [101, 130, 164, 10, 90, 100, 165, 170, 300],
            "up to 64 after it, and not itself"
        );

        // The next stall counts nothing twice and keeps what was promoted before.
        assert_eq!(state.promote_near(129, 64), 4);
        assert_eq!(state.promoted, 5);
        assert_eq!(queued(&state), [130, 164, 165, 170, 101, 10, 90, 100, 300]);
        assert_eq!(state.promote_near(u64::MAX, 64), 0);
        assert_eq!(state.promoted, 5);

        // Whoever takes a job out of the queue, it is not counted anymore.
        assert_eq!(state.next_job(None).map(|job| job.key), Some(key(130)));
        assert_eq!(state.promoted, 4);
        assert!(state.begin(key(165)));
        assert_eq!(state.promoted, 3);
        assert!(state.begin(key(90)), "not a promoted one");
        assert_eq!(state.promoted, 3);
        assert_eq!(state.evict(101), [] as [vk::Pipeline; 0]);
        assert_eq!(state.promoted, 2);
        assert_eq!(queued(&state), [164, 170, 10, 100, 300]);
        for promoted in [1, 0, 0] {
            assert!(state.next_job(None).is_some());
            assert_eq!(state.promoted, promoted);
        }
    }

    #[test]
    fn a_storm_passes_some_time_after_the_last_stall() {
        let mut state = PrewarmState::new(0);
        let stall = Instant::now();
        for id in 1..=3 {
            assert!(state.push(job(id)));
        }
        assert!(!state.is_storm(stall, true), "nothing promoted");
        assert_eq!(state.promote_near(0, 2), 2);
        state.last_stall = Some(stall);
        let before = stall + STORM_TIMEOUT.saturating_sub(Duration::from_millis(1));
        assert!(state.is_storm(before, false));
        assert!(
            state.is_storm(stall + STORM_TIMEOUT * 3, true),
            "the render thread is still compiling"
        );
        assert!(!state.is_storm(stall + STORM_TIMEOUT, false));
        assert_eq!(state.promoted, 0);
        assert_eq!(queued(&state), [1, 2, 3], "still to be compiled");
    }

    fn wait_until(what: &str, mut done: impl FnMut() -> bool) {
        let deadline = Instant::now() + Duration::from_secs(30);
        while !done() {
            assert!(Instant::now() < deadline, "{what}");
            std::thread::sleep(Duration::from_millis(5));
        }
    }

    #[test]
    fn workers_compile_what_a_stalled_render_thread_needs_next() {
        let gate = Arc::new(CompileGate::with_room(|| false));
        let foreground = Arc::new(ForegroundCompiles::default());
        let prewarm = capped_prewarmer(0xc005, &foreground, 0, Some(Arc::clone(&gate)));
        // Neither the render thread nor another background worker holds up a storm.
        foreground.begin();
        let turn = gate.lock();
        for id in [1, 2, 100, 101, 110, 120, 500] {
            prewarm.enqueue(job(id));
        }
        std::thread::sleep(Duration::from_millis(60));
        assert_eq!(prewarm.state.lock().queue.len(), 7, "nothing started");

        assert!(prewarm.claim(key(100)).is_none());
        wait_until("promoted jobs are compiled", || {
            let state = prewarm.state.lock();
            state.promoted == 0 && state.workers <= worker_limit(cpu_threads())
        });
        std::thread::sleep(Duration::from_millis(60));
        let others = queued(&prewarm.state.lock());
        assert_eq!(others, [1, 2, 500], "the others wait as before");
        assert!(prewarm.has_active_workers());
        prewarm.release(key(100));

        drop(turn);
        foreground.end();
        wait_until("workers finish", || !prewarm.has_active_workers());
        assert!(prewarm.state.lock().queue.is_empty());
    }

    #[test]
    fn new_programs_are_compiled_before_anything_else() {
        let gate = Arc::new(CompileGate::with_room(|| false));
        let foreground = Arc::new(ForegroundCompiles::default());
        let prewarm = capped_prewarmer(0xc00b, &foreground, 0, Some(Arc::clone(&gate)));
        // Neither the render thread nor another background worker holds them up.
        foreground.begin();
        let turn = gate.lock();
        prewarm.enqueue(job(1));
        prewarm.enqueue(job(2));
        for id in [7, 8, 7] {
            prewarm.enqueue_first_use(job(id));
        }
        wait_until("new programs are compiled", || {
            let state = prewarm.state.lock();
            state.promoted == 0 && state.compiling.is_empty()
        });
        std::thread::sleep(Duration::from_millis(60));
        assert_eq!(queued(&prewarm.state.lock()), [1, 2], "wait as before");
        assert!(prewarm.stop(Duration::from_secs(5)));
        prewarm.enqueue_first_use(job(9));
        assert!(!prewarm.has_active_workers(), "stopped");
        drop(turn);
        foreground.end();
    }

    #[test]
    fn new_programs_queue_up_in_the_order_they_were_created() {
        let mut state = PrewarmState::new(0);
        assert!(state.push(job(1)));
        for id in [9, 5] {
            assert!(state.push_promoted(job(id)));
        }
        assert!(!state.push_promoted(job(1)), "already queued");
        assert_eq!(queued(&state), [9, 5, 1]);
        assert_eq!(state.promoted, 2);
        assert_eq!(state.next_job(None).map(|job| job.key), Some(key(9)));
        assert!(!state.push_promoted(job(9)), "being compiled");
    }

    #[test]
    fn programs_of_the_disk_cache_are_not_taken_for_new_ones() {
        let prewarm = prewarmer(&Arc::default());
        prewarm.file.begin_startup_lookup();
        prewarm.enqueue_first_use(job(1));
        assert_eq!(queued(&prewarm.state.lock()), [] as [u64; 0]);
        assert!(!prewarm.has_active_workers());
    }

    #[test]
    fn a_worker_stands_in_for_a_render_thread_that_waits() {
        let prewarm = capped_prewarmer(0xc00c, &Arc::default(), 0, None);
        let mut state = prewarm.state.lock();
        let limit = prewarm.storm_limit(&state);
        state.last_stall = Some(Instant::now());
        for id in 1..=20 {
            assert!(state.push_promoted(job(id)));
        }
        // They cannot take anything while the state is locked.
        prewarm.start_storm_workers(&mut state);
        assert_eq!(state.workers, limit);
        state.claim_waits = true;
        prewarm.start_storm_workers(&mut state);
        assert_eq!(state.workers, limit + 1);
        prewarm.start_storm_workers(&mut state);
        assert_eq!(state.workers, limit + 1);

        let short = capped_prewarmer(0xc00d, &Arc::default(), 0, None);
        short.file.vram().report_exhausted(Instant::now());
        let mut short_state = short.state.lock();
        assert!(short_state.push_promoted(job(1)) && short_state.push_promoted(job(2)));
        short_state.claim_waits = true;
        short.start_storm_workers(&mut short_state);
        assert_eq!(short_state.workers, 1, "the game needs the VRAM");
        drop(short_state);
        drop(state);
        for prewarm in [prewarm, short] {
            wait_until("workers finish", || !prewarm.has_active_workers());
        }
    }

    #[test]
    fn no_more_pipelines_are_compiled_at_once_than_a_storm_allows() {
        let prewarm = capped_prewarmer(0xc00e, &Arc::default(), 0, None);
        let limit = prewarm.storm_limit(&prewarm.state.lock());
        // The render thread and the workers are busy with these.
        for id in 100..=100 + limit as u64 {
            assert!(prewarm.state.lock().begin(key(id)));
        }
        prewarm.enqueue_first_use(job(1));
        std::thread::sleep(Duration::from_millis(60));
        assert_eq!(queued(&prewarm.state.lock()), [1]);
        prewarm.release(key(100));
        wait_until("it gets its turn", || !prewarm.has_active_workers());
        assert_eq!(queued(&prewarm.state.lock()), [] as [u64; 0]);
    }

    #[test]
    fn low_priority_compiles_do_not_take_the_place_of_storm_workers() {
        let prewarm = capped_prewarmer(0xc010, &Arc::default(), 0, None);
        let mut state = prewarm.state.lock();
        let limit = prewarm.storm_limit(&state);
        assert!(state.push(job(1)));
        assert_eq!(state.next_calm_job(None).map(|job| job.key), Some(key(1)));
        assert_eq!(state.calm_compiles(), 1);
        state.workers = 1;
        state.last_stall = Some(Instant::now());
        for id in 2..=20 {
            assert!(state.push_promoted(job(id)));
        }
        // They cannot take anything while the state is locked.
        prewarm.start_storm_workers(&mut state);
        assert_eq!(state.workers, limit + 1);
        // The render thread and all storm workers may compile at once, besides that one.
        for id in 100..100 + limit as u64 {
            assert!(state.begin(key(id)));
        }
        let next = prewarm.next_job(&mut state, None, false);
        assert!(matches!(
            next,
            Some((_, Urgency::Promoted { lowered: false }))
        ));

        prewarm.file.vram().report_exhausted(Instant::now());
        assert_eq!(prewarm.workers_out_of_the_way(&state), 0, "VRAM is short");
        assert_eq!(state.finish(key(1), None), (None, false));
        assert_eq!(state.calm_compiles(), 0);
        state.workers -= 1;
        drop(state);
        assert!(prewarm.stop(Duration::from_secs(30)));
    }

    #[test]
    fn a_worker_that_stays_at_a_low_priority_is_replaced_in_a_storm() {
        let prewarm = capped_prewarmer(0xc011, &Arc::default(), 0, None);
        let mut state = prewarm.state.lock();
        state.workers = 1;
        state.last_stall = Some(Instant::now());
        for id in 1..=3 {
            assert!(state.push_promoted(job(id)));
        }
        // `None` stands for a thread whose priority cannot be raised again.
        assert!(prewarm.next_job(&mut state, None, true).is_none());
        assert_eq!(
            state.workers, 2,
            "the new one is there before the old one leaves"
        );
        assert_eq!(state.promoted, 3, "it leaves the jobs alone");
        state.workers -= 1;
        drop(state);
        wait_until("the new worker finishes", || !prewarm.has_active_workers());
        assert_eq!(queued(&prewarm.state.lock()), [] as [u64; 0]);

        // Jobs that nobody waits for are what such a worker is for.
        let mut state = prewarm.state.lock();
        assert!(state.push(job(9)));
        state.workers = 1;
        let next = prewarm.next_job(&mut state, None, true);
        assert!(matches!(next, Some((_, Urgency::Calm(_)))));
        assert_eq!(state.workers, 1);
        assert_eq!(state.calm_compiles(), 1);
        state.workers = 0;
    }

    #[test]
    fn a_second_calm_worker_runs_only_while_there_is_room() {
        for has_room in [false, true] {
            let gate = Arc::new(CompileGate::with_room(move || has_room));
            let prewarm = capped_prewarmer(0xc00f, &Arc::default(), 0, Some(gate));
            let expected = worker_limit(cpu_threads()).max(1 + usize::from(has_room));
            let limit = || prewarm.calm_worker_limit(&prewarm.state.lock());
            assert_eq!(limit(), expected);
            prewarm.file.vram().report_usage(3111, 3299, 0);
            assert_eq!(limit(), 1, "VRAM is tight");
            prewarm.file.vram().report_usage(3099, 3299, 512);
            assert_eq!(limit(), expected, "nothing is kept alive");
            prewarm.state.lock().max_live_programs = 8;
            assert_eq!(
                limit(),
                expected,
                "empty ready uses transient check despite spill"
            );
            prewarm.state.lock().ready.insert(key(1), pipeline(1));
            assert_eq!(limit(), 1, "something is kept alive below cap");
            {
                let mut state = prewarm.state.lock();
                for id in 2..=8 {
                    state.ready.insert(key(id), pipeline(id));
                }
            }
            assert_eq!(
                limit(),
                expected,
                "at cap, new compiles are transient despite spill"
            );
            prewarm.state.lock().ready.clear();
        }
    }

    /// A gate that always has enough RAM for what can wait.
    fn gate_with_ram() -> Arc<CompileGate> {
        Arc::new(CompileGate::with_memory(true, || true))
    }

    #[test]
    fn a_storm_on_a_gpu_with_little_vram_gets_two_workers_while_there_is_ram() {
        assert_eq!(storm_worker_limit(6, true, 15), 2, "6 cores, 4 GiB of VRAM");
        let prewarm = capped_prewarmer(0xc014, &Arc::default(), 0, Some(gate_with_ram()));
        let limit = storm_worker_limit(cpu_threads(), false, u64::MAX);
        // What does not fit into VRAM anymore stays elsewhere for the rest of the session.
        prewarm.file.vram().report_usage(3250, 3299, 700);
        let mut state = prewarm.state.lock();
        assert_eq!(prewarm.storm_limit(&state), limit);

        // The loader queues compute programs between graphics programs, so those that the
        // game uses next are all there when the first dispatch stalls.
        for id in (1..=200).filter(|id| id / 16 % 2 == 0) {
            assert!(state.push(job(id)));
        }
        assert_eq!(state.promote_near(100, STORM_REACH), 32);
        state.last_stall = Some(Instant::now());
        // They cannot take anything while the state is locked.
        prewarm.start_storm_workers(&mut state);
        assert_eq!(state.workers, limit);
        drop(state);
        assert!(prewarm.stop(Duration::from_secs(30)));

        let now = Instant::now();
        prewarm.file.vram().report_exhausted(now);
        assert_eq!(prewarm.storm_limit(&prewarm.state.lock()), 1);
    }

    /// A gate of a small CPU, and whether there is enough RAM. At first, there is not.
    fn gate_without_ram() -> (Arc<CompileGate>, Arc<AtomicBool>) {
        let has_memory = Arc::new(AtomicBool::new(false));
        let shared = Arc::clone(&has_memory);
        let gate = CompileGate::with_memory(true, move || shared.load(Ordering::Relaxed));
        (Arc::new(gate), has_memory)
    }

    #[test]
    fn only_what_a_dispatch_needs_is_compiled_while_ram_is_short() {
        let (gate, has_memory) = gate_without_ram();
        let prewarm = capped_prewarmer(0xc012, &Arc::default(), 0, Some(Arc::clone(&gate)));
        for id in [1, 2, 300] {
            prewarm.enqueue(job(id));
        }
        // A worker that only waits for RAM does not keep the caches from being saved, nor
        // others from compiling.
        wait_until("the worker waits", || !prewarm.has_active_workers());
        assert!(prewarm.state.lock().workers > 0, "still there");
        assert!(!gate.is_locked());
        assert_eq!(queued(&prewarm.state.lock()), [1, 2, 300]);

        prewarm.enqueue_first_use(job(7));
        wait_until("a new program is compiled", || {
            let state = prewarm.state.lock();
            state.promoted == 0 && state.compiling.is_empty()
        });
        assert!(prewarm.claim(key(1)).is_none());
        wait_until("what follows a stall is compiled", || {
            let state = prewarm.state.lock();
            state.promoted == 0 && state.compiling.len() == 1
        });
        prewarm.release(key(1));
        wait_until("the worker waits again", || !prewarm.has_active_workers());
        assert_eq!(queued(&prewarm.state.lock()), [300], "nobody needs it");

        has_memory.store(true, Ordering::Relaxed);
        prewarm.changed.notify_all();
        wait_until("all are compiled", || prewarm.state.lock().workers == 0);
        assert_eq!(queued(&prewarm.state.lock()), [] as [u64; 0]);
        assert_eq!(prewarm.state.lock().sleeping_workers, 0);

        // Waiting for RAM does not keep a worker from stopping.
        has_memory.store(false, Ordering::Relaxed);
        prewarm.enqueue(job(4));
        assert!(prewarm.stop(Duration::from_secs(20)));
    }

    #[test]
    fn late_jobs_are_looked_up_even_while_ram_is_short() {
        let (gate, has_memory) = gate_without_ram();
        let prewarm = capped_prewarmer(0xc015, &Arc::default(), 0, Some(Arc::clone(&gate)));
        prewarm.file.begin_startup_lookup();
        assert!(prewarm.file.finish_startup_lookup());
        prewarm.finish_startup_lookup();
        let turn = gate.lock();
        for id in [300, 1, 2] {
            prewarm.enqueue(job(id));
            // The last worker is still there, waiting for RAM.
            wait_until("it is looked up", || {
                let state = prewarm.state.lock();
                state.to_look_up.is_empty() && state.workers == state.sleeping_workers
            });
        }
        assert_eq!(
            queued(&prewarm.state.lock()),
            [1, 2, 300],
            "missing ones wait"
        );
        assert_eq!(prewarm.file.compiled(), 0);

        drop(turn);
        has_memory.store(true, Ordering::Relaxed);
        prewarm.changed.notify_all();
        wait_until("all are compiled", || prewarm.state.lock().workers == 0);
        assert_eq!(queued(&prewarm.state.lock()), [] as [u64; 0]);
    }

    #[test]
    fn what_was_looked_up_or_is_gone_is_not_looked_up_again() {
        let mut state = PrewarmState::new(0);
        for id in 1..=5 {
            assert!(state.push(job(id)));
            state.to_look_up.push_back(key(id));
        }
        // A dispatch got to the first one, and the second one was deleted.
        assert!(state.begin(key(1)));
        assert_eq!(state.evict(2), []);
        assert_eq!(state.promote_near(3, 1), 1);
        assert_eq!(queued(&state), [4, 3, 5]);

        assert_eq!(state.next_look_up(None).map(|job| job.key), Some(key(3)));
        assert_eq!(state.promoted, 1);
        assert_eq!(state.calm_compiles(), 1, "does not hold up a storm");
        assert_eq!(state.next_look_up(None).map(|job| job.key), Some(key(4)));
        assert_eq!(state.promoted, 0);
        // The missing one is queued again.
        assert_eq!(state.finish(key(3), None), (None, false));
        assert!(state.push(job(3)));
        assert_eq!(state.next_look_up(None).map(|job| job.key), Some(key(5)));
        assert!(state.next_look_up(None).is_none());
        assert_eq!(queued(&state), [3]);
    }

    #[test]
    fn a_storm_has_a_single_worker_while_ram_is_short() {
        let (gate, has_memory) = gate_without_ram();
        let prewarm = capped_prewarmer(0xc013, &Arc::default(), 8, Some(gate));
        let mut state = prewarm.state.lock();
        assert_eq!(prewarm.storm_limit(&state), 1);
        state.last_stall = Some(Instant::now());
        for id in 1..=5 {
            assert!(state.push_promoted(job(id)));
        }
        state.claim_waits = true;
        prewarm.start_storm_workers(&mut state);
        assert_eq!(state.workers, 1, "none stands in for the render thread");

        // Take the first job from it, which it cannot do while the state is locked.
        let next = prewarm.next_job(&mut state, None, false);
        assert!(matches!(
            next,
            Some((_, Urgency::Promoted { lowered: false }))
        ));
        assert!(state.has_storm_compile());
        drop(state);
        std::thread::sleep(Duration::from_millis(60));
        assert_eq!(queued(&prewarm.state.lock()), [2, 3, 4, 5], "one at a time");
        prewarm.release(key(1));
        wait_until("the others follow", || !prewarm.has_active_workers());
        assert_eq!(queued(&prewarm.state.lock()), [] as [u64; 0]);

        has_memory.store(true, Ordering::Relaxed);
        assert_eq!(
            prewarm.storm_limit(&prewarm.state.lock()),
            storm_worker_limit(cpu_threads(), false, host_memory_gib())
        );
    }

    #[test]
    fn small_cpu_throttles_speculative_storm_while_foreground_compiles() {
        let foreground = Arc::new(ForegroundCompiles::default());
        let prewarm = capped_prewarmer(0xc018, &foreground, 0, Some(gate_with_ram()));
        let full_limit = prewarm.storm_limit(&prewarm.state.lock());
        assert!(full_limit >= 2);

        // While foreground compilation is active and nobody waits in `claim()`, a small CPU
        // caps speculative storm concurrency to at most one lowered-priority worker total
        // (including any in-flight calm compiles).
        foreground.begin();
        let calm_key = {
            let mut state = prewarm.state.lock();
            state.last_stall = Some(Instant::now());
            for id in 1..=10 {
                assert!(state.push_promoted(job(id)));
            }
            assert!(prewarm.should_throttle_speculative_storm(&state, true));
            prewarm.start_storm_workers(&mut state);
            assert_eq!(state.workers, 1, "must not spawn multiple storm workers");

            // Even a lowered worker takes the single throttled slot at lowered priority
            // without spawning a normal-priority replacement thread.
            let first = prewarm.next_job(&mut state, None, true);
            let Some((first_job, Urgency::Promoted { lowered: true })) = first else {
                panic!("expected throttled lowered-priority promoted job");
            };
            assert_eq!(state.workers, 1, "no replacement normal-priority worker");
            assert_eq!(state.active_worker_compiles(), 1);
            assert_eq!(state.finish(first_job.key, None), (None, false));

            // An active calm compile occupies the single allowed background compile slot.
            let calm_job = state.next_calm_job(None).expect("calm job");
            assert_eq!(state.calm_compiles(), 1);
            assert_eq!(state.active_worker_compiles(), 1);
            calm_job.key
        };

        // The spawned worker must stay paused while the calm compile occupies the single
        // throttled background compile slot.
        std::thread::sleep(Duration::from_millis(60));
        {
            let mut state = prewarm.state.lock();
            assert_eq!(
                queued(&state),
                [3, 4, 5, 6, 7, 8, 9, 10],
                "in-flight calm compile must block launching a second speculative storm compile"
            );

            // Once a foreground `claim()` is actively waiting on a worker, full storm
            // throughput resumes immediately at normal priority.
            state.add_waiter(calm_key);
            assert!(!prewarm.should_throttle_speculative_storm(&state, true));
            let urgent = prewarm.next_job(&mut state, None, false);
            let Some((urgent_job, Urgency::Promoted { lowered: false })) = urgent else {
                panic!("expected unthrottled normal-priority promoted job when waiter exists");
            };
            state.remove_waiter(calm_key);
            assert_eq!(state.finish(calm_key, None), (None, false));
            assert_eq!(state.finish(urgent_job.key, None), (None, false));

            // Immediately after foreground finishes, cooldown still keeps speculative
            // storm throttled; once cooldown expires, full storm throughput resumes.
            foreground.end();
            assert!(foreground.is_busy());
            assert!(prewarm.should_throttle_speculative_storm(&state, foreground.is_busy()));
            foreground.clear_cooldown();
            assert!(!foreground.is_busy());
            assert!(!prewarm.should_throttle_speculative_storm(&state, foreground.is_busy()));
            prewarm.start_storm_workers(&mut state);
            assert_eq!(state.workers, full_limit);
        }
        assert!(prewarm.stop(Duration::from_secs(20)));
    }

    #[test]
    fn a_storm_starts_more_workers_but_no_more_than_it_has_jobs_for() {
        let prewarm = prewarmer(&Arc::new(ForegroundCompiles::default()));
        {
            // They cannot take anything while the state is locked.
            let mut state = prewarm.state.lock();
            for id in 1..=8 {
                assert!(state.push(job(id)));
            }
            prewarm.start_workers(&mut state, worker_limit(6));
            assert_eq!(state.workers, 1);
            assert_eq!(state.promote_near(0, STORM_REACH), 8);
            state.last_stall = Some(Instant::now());
            let limit = storm_worker_limit(6, false, 31);
            prewarm.start_workers(&mut state, limit.min(2));
            assert_eq!(state.workers, 2);
            prewarm.start_workers(&mut state, limit.min(8));
            assert_eq!(state.workers, 4);
        }
        wait_until("workers finish", || !prewarm.has_active_workers());
        assert!(prewarm.state.lock().queue.is_empty());
    }

    #[test]
    fn a_storm_starts_no_more_workers_after_an_allocation_did_not_fit() {
        let foreground = Arc::new(ForegroundCompiles::default());
        let prewarm = capped_prewarmer(0xc009, &foreground, 8, None);
        foreground.begin();
        // The device trims when an allocation does not fit.
        assert_eq!(prewarm.trim_live_handles(), 0);
        for id in 1..=8 {
            prewarm.enqueue(job(id));
        }
        assert!(prewarm.claim(key(1)).is_none());
        {
            let state = prewarm.state.lock();
            assert_eq!(state.promoted, 7);
            assert_eq!(state.workers, 1);
        }
        // Even promoted jobs wait for the render thread then.
        std::thread::sleep(Duration::from_millis(60));
        assert_eq!(queued(&prewarm.state.lock()), [2, 3, 4, 5, 6, 7, 8]);
        prewarm.release(key(1));

        foreground.end();
        wait_until("the worker finishes", || !prewarm.has_active_workers());
        assert!(prewarm.state.lock().queue.is_empty());
    }

    #[test]
    fn extra_storm_workers_exit_once_an_allocation_does_not_fit() {
        let prewarm = capped_prewarmer(0xc00a, &Arc::default(), 8, None);
        let mut state = prewarm.state.lock();
        for id in 1..=4 {
            assert!(state.push(job(id)));
        }
        assert_eq!(state.promote_near(0, STORM_REACH), 4);
        state.last_stall = Some(Instant::now());
        state.workers = 2;
        // Little free VRAM does not matter to them.
        prewarm.file.vram().report_usage(3111, 3299, 0);
        let first = prewarm.next_job(&mut state, None, false);
        assert!(matches!(
            first,
            Some((_, Urgency::Promoted { lowered: false }))
        ));
        prewarm.file.vram().report_exhausted(Instant::now());
        assert!(prewarm.next_job(&mut state, None, false).is_none());
        // The one that is left goes on.
        state.workers = 1;
        assert!(prewarm.next_job(&mut state, None, false).is_some());
        let left = queued(&state);
        drop(state);
        assert_eq!(left, [3, 4]);
    }

    #[test]
    fn dispatches_of_cached_pipelines_do_not_start_a_storm() {
        let foreground = Arc::new(ForegroundCompiles::default());
        let prewarm = capped_prewarmer(0xc006, &foreground, 0, None);
        finish_fake(&prewarm, 1, 10);
        foreground.begin();
        prewarm.enqueue(job(2));
        // It was not kept alive, but creating it again takes no time.
        assert!(prewarm.claim(key(1)).is_none());
        prewarm.release(key(1));
        assert_eq!(prewarm.state.lock().promoted, 0);
        assert!(prewarm.state.lock().last_stall.is_none());
        std::thread::sleep(Duration::from_millis(60));
        assert_eq!(queued(&prewarm.state.lock()), [2]);
        assert!(prewarm.stop(Duration::from_secs(5)));
        foreground.end();
    }

    /// A prewarmer like the one of `device`, but with a cache of its own, which the
    /// caller has to destroy.
    fn real_prewarmer(
        device: &VulkanDevice,
        cache: vk::PipelineCache,
        max_live_programs: usize,
    ) -> Arc<ComputePrewarmer> {
        let dev = device.device().clone();
        let file = DriverPipelineCache::with_single(dev.clone(), cache);
        Arc::new(ComputePrewarmer::new(
            dev,
            Arc::new(file),
            Arc::default(),
            max_live_programs,
            None,
        ))
    }

    fn new_cache(dev: &ash::Device, data: &[u8]) -> vk::PipelineCache {
        let info = vk::PipelineCacheCreateInfo::default().initial_data(data);
        // SAFETY: valid create info; the caller destroys the cache.
        unsafe { dev.create_pipeline_cache(&info, None) }.expect("pipeline cache")
    }

    #[test]
    fn startup_only_looks_up_what_the_driver_cache_has() {
        let Ok(device) = VulkanDevice::new() else {
            eprintln!("skipping: Vulkan unavailable");
            return;
        };
        if !device.pipeline_creation_cache_control_supported() {
            eprintln!("skipping: pipelineCreationCacheControl unavailable");
            return;
        }
        let dev = device.device();
        let layout = test_shaders::Layout::new(dev);
        let cache = new_cache(dev, &[]);
        // The driver takes far longer than the lookup may take below for each of these.
        let jobs: Vec<_> = (1..=4).map(|id| layout.job(id, 3000)).collect();

        let before = real_prewarmer(&device, cache, 0);
        let started = Instant::now();
        before.compile_now(&jobs[1]);
        let compile_time = started.elapsed();
        assert!(before.file.has_unsaved());

        let prewarm = real_prewarmer(&device, cache, 8);
        prewarm.file.begin_startup_lookup();
        let started = Instant::now();
        for job in jobs.iter().rev() {
            prewarm.compile_now(job);
        }
        let lookup_time = started.elapsed();
        assert!(
            lookup_time < compile_time,
            "4 lookups took {lookup_time:?}, 1 compile {compile_time:?}"
        );
        {
            let state = prewarm.state.lock();
            assert_eq!(state.ready.len(), 1);
            assert!(state.ready.contains_key(&jobs[1].key));
            assert_eq!(state.found_at_startup, 1);
            assert_eq!(queued(&state), [1, 3, 4], "missing ones in first-use order");
            assert_eq!(state.workers, 0, "not before everything was looked up");
        }
        assert!(!prewarm.file.has_unsaved(), "nothing new");

        assert!(prewarm.file.finish_startup_lookup());
        assert!(!prewarm.file.finish_startup_lookup());
        prewarm.finish_startup_lookup();
        wait_until("missing pipelines are compiled", || {
            !prewarm.has_active_workers()
        });
        assert_eq!(prewarm.state.lock().ready.len(), 4);
        assert_eq!(prewarm.file.compiled(), 3);

        // Without a lookup, the calling thread compiles as it always did.
        let late = layout.job(5, 10);
        prewarm.compile_now(&late);
        assert!(prewarm.state.lock().ready.contains_key(&late.key));

        assert!(prewarm.stop(Duration::from_secs(60)));
        // SAFETY: no worker is left that uses the cache.
        unsafe { dev.destroy_pipeline_cache(cache, None) };
    }

    #[test]
    fn workers_only_compile_what_the_driver_cache_does_not_have() {
        let Ok(device) = VulkanDevice::new() else {
            eprintln!("skipping: Vulkan unavailable");
            return;
        };
        if !device.pipeline_creation_cache_control_supported() {
            eprintln!("skipping: pipelineCreationCacheControl unavailable");
            return;
        }
        let dev = device.device();
        let layout = test_shaders::Layout::new(dev);
        let cache = new_cache(dev, &[]);
        let jobs: Vec<_> = (1..=3).map(|id| layout.job(id, 10)).collect();
        real_prewarmer(&device, cache, 0).compile_now(&jobs[1]);

        // The game is already running when they are queued.
        let prewarm = real_prewarmer(&device, cache, 8);
        prewarm.file.begin_startup_lookup();
        assert!(prewarm.file.finish_startup_lookup());
        prewarm.finish_startup_lookup();
        for job in &jobs {
            prewarm.enqueue(job.clone());
        }
        wait_until("all are ready", || !prewarm.has_active_workers());
        assert_eq!(prewarm.state.lock().ready.len(), 3);
        assert_eq!(prewarm.file.compiled(), 2, "the other one was found");

        assert!(prewarm.stop(Duration::from_secs(60)));
        // SAFETY: no worker is left that uses the cache.
        unsafe { dev.destroy_pipeline_cache(cache, None) };
    }

    /// How well compiles on several threads scale, depending on the caches they use. The
    /// result is why workers share a cache; run it again for other drivers:
    ///
    /// `__GL_SHADER_DISK_CACHE=0 cargo test --release -p ryujinx-graphics-vulkan --lib \
    /// pipeline_cache_scaling -- --ignored --nocapture --test-threads=1`
    #[test]
    #[ignore = "benchmark that keeps the CPU busy for about a minute"]
    fn pipeline_cache_scaling() {
        const JOBS: u32 = 12;
        let device = VulkanDevice::new().expect("Vulkan");
        let dev = device.device();
        let layout = test_shaders::Layout::new(dev);
        let null = vk::PipelineCache::null();
        for (threads, strategy) in [
            (1, "shared"),
            (4, "shared"),
            (4, "one each, merged"),
            (4, "none"),
        ] {
            let main = new_cache(dev, &[]);
            let jobs: Vec<_> = (0..JOBS).map(|id| layout.job(id.into(), 6000)).collect();
            let queue = Mutex::new(jobs.iter());
            let merge = Mutex::new(Duration::ZERO);
            let started = Instant::now();
            std::thread::scope(|scope| {
                for _ in 0..threads {
                    scope.spawn(|| {
                        loop {
                            let Some(job) = queue.lock().next() else {
                                break;
                            };
                            let cache = match strategy {
                                "shared" => main,
                                "none" => null,
                                _ => new_cache(dev, &[]),
                            };
                            let compiler = real_prewarmer(&device, cache, 0);
                            compiler.compile_now(job);
                            assert_eq!(compiler.file.compiled(), 1);
                            if cache != main && cache != null {
                                let mut merge = merge.lock();
                                let started = Instant::now();
                                // SAFETY: `merge` is locked, so nothing else uses `main`.
                                unsafe {
                                    dev.merge_pipeline_caches(main, &[cache]).expect("merge");
                                    dev.destroy_pipeline_cache(cache, None);
                                }
                                *merge += started.elapsed();
                            }
                        }
                    });
                }
            });
            let compiled = started.elapsed();
            let merge = *merge.lock();
            eprintln!(
                "{threads} threads, cache: {strategy}: {JOBS} pipelines in {compiled:.0?}, of that {merge:.1?} merging"
            );
            if strategy != "none" && device.pipeline_creation_cache_control_supported() {
                let lookup = real_prewarmer(&device, main, 0);
                lookup.file.begin_startup_lookup();
                let started = Instant::now();
                for job in &jobs {
                    lookup.compile_now(job);
                }
                let mean = started.elapsed() / JOBS;
                let found = lookup.state.lock().found_at_startup;
                eprintln!("    then {found} found in the cache, {mean:.2?} each");
            }
            // SAFETY: all threads are done with the cache.
            unsafe { dev.destroy_pipeline_cache(main, None) };
        }
    }

    /// Get the pipeline of `job` like the render thread does for its first dispatch, and throw
    /// it away.
    ///
    /// A worker that is compiling it right now hands it over, even if the prewarmer keeps no
    /// pipelines alive. This thread only has to compile it otherwise, and must not release
    /// what it did not reserve.
    fn dispatch(prewarm: &Arc<ComputePrewarmer>, job: &ComputeJob) {
        let handed_over = prewarm.claim(job.key);
        let pipeline = handed_over.or_else(|| {
            let compiled = prewarm.compile(job, false);
            prewarm.release(job.key);
            compiled
        });
        let pipeline = pipeline.expect("handed over or compiled");
        // SAFETY: never bound.
        unsafe { prewarm.device.destroy_pipeline(pipeline, None) };
    }

    #[test]
    fn a_dispatch_gets_its_pipeline_from_a_worker_or_compiles_it() {
        let Ok(device) = VulkanDevice::new() else {
            eprintln!("skipping: Vulkan unavailable");
            return;
        };
        let dev = device.device();
        let layout = test_shaders::Layout::new(dev);
        let cache = new_cache(dev, &[]);
        let prewarm = real_prewarmer(&device, cache, 0);

        // A worker is on it, so its pipeline is handed over: nobody else could compile it.
        let first = layout.job(1, 10);
        assert!(prewarm.state.lock().begin(first.key));
        let dispatched = first.clone();
        let render = Arc::clone(&prewarm);
        let render_thread = std::thread::spawn(move || dispatch(&render, &dispatched));
        wait_until("the dispatch waits", || {
            prewarm.state.lock().waiters.contains_key(&first.key)
        });
        let compiled = prewarm.compile(&first, false);
        assert!(compiled.is_some());
        prewarm.finish(&mut prewarm.state.lock(), first.key, compiled);
        render_thread.join().expect("no panic after a handover");
        assert_eq!(prewarm.file.compiled(), 1);

        // It was not kept, so the next dispatch creates it again, as for a new one.
        dispatch(&prewarm, &first);
        dispatch(&prewarm, &layout.job(2, 10));
        assert!(prewarm.state.lock().ready.is_empty());
        assert!(prewarm.state.lock().waiters.is_empty());
        assert!(
            prewarm.state.lock().compiling.is_empty(),
            "nothing is left reserved"
        );
        assert!(prewarm.stop(Duration::from_secs(60)));
        // SAFETY: no worker is left that uses the cache.
        unsafe { dev.destroy_pipeline_cache(cache, None) };
    }

    /// How much sooner a render thread that needs many missing pipelines in a row gets
    /// through them with the help of the workers. Run it like the benchmark above.
    #[test]
    #[ignore = "benchmark that keeps the CPU busy for about a minute"]
    fn storm_speedup() {
        const JOBS: u64 = 24;
        let device = VulkanDevice::new().expect("Vulkan");
        let dev = device.device();
        let layout = test_shaders::Layout::new(dev);
        for with_workers in [false, true] {
            let cache = new_cache(dev, &[]);
            let prewarm = real_prewarmer(&device, cache, 0);
            let jobs: Vec<_> = (0..JOBS).map(|id| layout.job(id, 6000)).collect();
            prewarm.foreground.begin();
            if with_workers {
                for job in &jobs {
                    prewarm.enqueue(job.clone());
                }
            }
            let started = Instant::now();
            let mut longest = Duration::ZERO;
            for job in &jobs {
                let started = Instant::now();
                dispatch(&prewarm, job);
                longest = longest.max(started.elapsed());
            }
            eprintln!(
                "{JOBS} dispatches, workers: {with_workers}: {:.0?}, longest wait {longest:.0?}",
                started.elapsed()
            );
            prewarm.foreground.end();
            assert!(prewarm.stop(Duration::from_secs(60)));
            // SAFETY: no worker is left that uses the cache.
            unsafe { dev.destroy_pipeline_cache(cache, None) };
        }
    }

    /// How much sooner a render thread gets through programs that the game has just created
    /// if they are compiled from then on. Run it like the benchmarks above.
    #[test]
    #[ignore = "benchmark that keeps the CPU busy for about a minute"]
    fn first_use_speedup() {
        const JOBS: u64 = 8;
        let device = VulkanDevice::new().expect("Vulkan");
        let dev = device.device();
        let layout = test_shaders::Layout::new(dev);
        for ahead in [false, true] {
            let cache = new_cache(dev, &[]);
            let prewarm = real_prewarmer(&device, cache, 0);
            let jobs: Vec<_> = (0..JOBS).map(|id| layout.job(id, 6000)).collect();
            let started = Instant::now();
            for job in &jobs {
                if ahead {
                    prewarm.enqueue_first_use(job.clone());
                }
            }
            for job in &jobs {
                prewarm.foreground.begin();
                dispatch(&prewarm, job);
                prewarm.foreground.end();
            }
            eprintln!(
                "{JOBS} new programs, compiled ahead: {ahead}: {:.1?}",
                started.elapsed()
            );
            assert!(prewarm.stop(Duration::from_secs(60)));
            // SAFETY: no worker is left that uses the cache.
            unsafe { dev.destroy_pipeline_cache(cache, None) };
        }
    }

    #[test]
    fn workers_wait_for_the_render_thread() {
        let foreground = Arc::new(ForegroundCompiles::default());
        let prewarm = prewarmer(&foreground);
        foreground.begin();
        for id in 1..=3 {
            prewarm.enqueue(job(id));
        }
        std::thread::sleep(Duration::from_millis(100));
        assert!(prewarm.has_active_workers());
        assert_eq!(prewarm.state.lock().queue.len(), 3, "nothing started");
        // The render thread still gets the pipeline it needs without waiting. No program
        // was first used after this one, so it does not start a storm.
        assert!(prewarm.claim(key(3)).is_none());
        prewarm.release(key(3));
        assert_eq!(prewarm.state.lock().queue.len(), 2);

        foreground.end();
        let deadline = Instant::now() + Duration::from_secs(30);
        while prewarm.has_active_workers() {
            assert!(Instant::now() < deadline, "workers resume");
            std::thread::sleep(Duration::from_millis(5));
        }
        assert!(prewarm.state.lock().queue.is_empty());
    }

    #[test]
    fn paused_workers_stop_at_once() {
        let foreground = Arc::new(ForegroundCompiles::default());
        let prewarm = prewarmer(&foreground);
        foreground.begin();
        prewarm.enqueue(job(1));
        assert!(prewarm.has_active_workers());

        let started = Instant::now();
        assert!(prewarm.stop(Duration::from_secs(30)));
        assert!(started.elapsed() < Duration::from_secs(5));
        assert!(!prewarm.has_active_workers());
        prewarm.enqueue(job(2));
        assert!(!prewarm.has_active_workers(), "nothing starts after a stop");
    }

    #[test]
    #[allow(clippy::significant_drop_tightening)] // `Worker` holds `state` on purpose.
    fn a_panicking_worker_is_signed_off() {
        let prewarm = prewarmer(&Arc::new(ForegroundCompiles::default()));
        prewarm.state.lock().workers = 1;
        assert!(prewarm.state.lock().push(job(1)));
        let shared = Arc::clone(&prewarm);
        let result = std::thread::spawn(move || {
            let mut worker = Worker {
                prewarm: &shared,
                state: shared.state.lock(),
                compiling: None,
            };
            worker.compiling = worker.state.next_job(None).map(|job| job.key);
            MutexGuard::unlocked(&mut worker.state, || panic!("compiler bug"));
        })
        .join();
        assert!(result.is_err());
        assert!(prewarm.claim(key(1)).is_none(), "does not wait for it");
        assert!(prewarm.stop(Duration::ZERO));
    }

    #[test]
    fn device_teardown_does_not_wait_for_a_stuck_compile() {
        let Ok(device) = VulkanDevice::new() else {
            eprintln!("skipping: Vulkan unavailable");
            return;
        };
        let dir = std::env::temp_dir().join(format!("ryujinx_vk_stuck_{}", std::process::id()));
        device.set_pipeline_cache_path(dir.join("vulkan_pso.bin"));
        device.finish_startup_lookup();
        let prewarm = Arc::clone(device.compute_prewarm());
        let raw = device.device().clone();
        let layout = test_shaders::Layout::new(&raw);
        let add = |program_id| {
            let job = layout.job(program_id, 10);
            prewarm
                .file
                .add_program(program_id, &job.spirv.decompress_stages());
            prewarm.compile_now(&job);
            prewarm.file.program_file(program_id).expect("path is set")
        };
        let stuck = add(1);
        let (mut id, mut other) = (2, add(2));
        while other == stuck {
            id += 1;
            other = add(id);
        }

        // Stand in for a worker that the driver does not return from.
        prewarm.state.lock().workers = 1;
        let compiling = prewarm.file.lease(1);
        device.save_pipeline_cache();
        assert!(other.exists(), "a flush saves what it can");
        assert!(!stuck.exists());
        std::fs::remove_file(&other).expect("remove");

        let started = Instant::now();
        drop(device);
        assert!(started.elapsed() < Duration::from_secs(20));
        assert!(other.exists(), "saved without the busy cache");
        assert!(!stuck.exists());
        drop(compiling);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn background_pipelines_reach_their_first_dispatch() {
        let Ok(device) = VulkanDevice::new() else {
            eprintln!("skipping: Vulkan unavailable");
            return;
        };
        let dev = device.device();
        let bindings = [vk::DescriptorSetLayoutBinding::default()
            .binding(0)
            .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
            .descriptor_count(1)
            .stage_flags(vk::ShaderStageFlags::COMPUTE)];
        let set_info = vk::DescriptorSetLayoutCreateInfo::default().bindings(&bindings);
        // SAFETY: valid create info; destroyed below.
        let set_layouts =
            [unsafe { dev.create_descriptor_set_layout(&set_info, None) }.expect("set layout")];
        let layout_info = vk::PipelineLayoutCreateInfo::default().set_layouts(&set_layouts);
        // SAFETY: as above.
        let pipeline_layout =
            unsafe { dev.create_pipeline_layout(&layout_info, None) }.expect("pipeline layout");

        let bytes: Vec<u8> = crate::shaders::FILL_COMP_SPV
            .iter()
            .flat_map(|word| word.to_le_bytes())
            .collect();
        let spirv = crate::program::CompressedSpirv::from_stages(&[(ShaderStage::Compute, bytes)]);
        let key = |program_id| ComputePipelineKey {
            program_id,
            pipeline_layout,
        };
        let job = |program_id| ComputeJob {
            key: key(program_id),
            spirv: spirv.clone(),
            subgroup_size: None,
            require_full_subgroups: false,
        };
        // The device's own prewarmer keeps no pipelines on 4 GiB GPUs.
        let own = device.compute_prewarm();
        let prewarm = Arc::new(ComputePrewarmer::new(
            own.device.clone(),
            Arc::clone(&own.file),
            Arc::clone(&own.foreground),
            16,
            Some(Arc::new(CompileGate::new())),
        ));

        prewarm.compile_now(&job(1));
        for id in 2..10 {
            prewarm.enqueue(job(id));
        }
        for id in 1..10 {
            let Some(compiled) = prewarm.claim(key(id)) else {
                assert_ne!(id, 1, "compiled on this thread above");
                // This thread got there before the workers did.
                prewarm.release(key(id));
                continue;
            };
            assert_ne!(compiled, vk::Pipeline::null());
            // SAFETY: never bound.
            unsafe { dev.destroy_pipeline(compiled, None) };
        }

        assert!(prewarm.stop(Duration::from_secs(60)), "workers finish");
        // SAFETY: no worker uses the layouts anymore.
        unsafe {
            dev.destroy_pipeline_layout(pipeline_layout, None);
            dev.destroy_descriptor_set_layout(set_layouts[0], None);
        }
    }

    #[test]
    fn waiting_claim_receives_live_pipeline_even_with_zero_live_cap() {
        const DEVICE: u64 = 0xc00b;
        let prewarm = capped_prewarmer(DEVICE, &Arc::default(), 0, None);
        let k = key(77);
        assert!(prewarm.state.lock().begin(k));

        let claim_prewarm = Arc::clone(&prewarm);
        let claimer = std::thread::spawn(move || claim_prewarm.claim(k));

        wait_until("claim registers waiter", || {
            prewarm.state.lock().waiters.get(&k).copied() == Some(1)
        });

        // Finishing while a waiter is blocked must hand off the live handle even
        // though `max_live_programs == 0`, without destroying it first.
        prewarm.finish(&mut prewarm.state.lock(), k, Some(pipeline(777)));
        assert_eq!(claimer.join().expect("claimer join"), Some(pipeline(777)));
        assert_eq!(fake_device::destroyed(DEVICE), [] as [u64; 0]);
        assert!(prewarm.state.lock().waiters.is_empty());
        assert!(prewarm.state.lock().ready.is_empty());

        // Without a waiter, `max_live_programs == 0` still destroys immediately.
        finish_fake(&prewarm, 78, 788);
        assert_eq!(fake_device::destroyed(DEVICE), [788]);
    }

    #[test]
    fn compute_job_propagates_require_full_subgroups_flag() {
        use crate::pipeline_cache::compute_require_full_subgroups;

        assert!(compute_require_full_subgroups(
            Some(32),
            Some(32),
            Some((64, 1, 1))
        ));
        assert!(compute_require_full_subgroups(
            Some(32),
            Some(32),
            Some((32, 32, 1))
        ));
        assert!(!compute_require_full_subgroups(
            Some(32),
            Some(32),
            Some((16, 1, 1))
        ));
        assert!(!compute_require_full_subgroups(
            Some(32),
            Some(16),
            Some((32, 32, 1))
        ));
        assert!(!compute_require_full_subgroups(
            None,
            Some(32),
            Some((64, 1, 1))
        ));
        assert!(!compute_require_full_subgroups(
            Some(32),
            None,
            Some((64, 1, 1))
        ));
        assert!(!compute_require_full_subgroups(Some(32), Some(32), None));

        let mut state = PrewarmState::new(0);
        let mut j = job(99);
        j.subgroup_size = Some(32);
        j.require_full_subgroups = true;
        assert!(state.push(j));
        let dequeued = state.next_job(None).expect("job");
        assert_eq!(dequeued.subgroup_size, Some(32));
        assert!(dequeued.require_full_subgroups);
    }

    #[test]
    fn finish_startup_lookup_skips_workers_when_stopped() {
        let prewarm = capped_prewarmer(0xc00c, &Arc::default(), 0, None);
        assert!(prewarm.state.lock().push(job(1)));
        prewarm.cancel();
        prewarm.finish_startup_lookup();
        assert!(!prewarm.has_active_workers());
    }

    #[test]
    fn progress_reports_pending_and_compiled_counts() {
        let prewarm = capped_prewarmer(0xc00d, &Arc::default(), 4, None);
        assert_eq!(prewarm.progress(), (0, 0, 0, 0));

        assert!(prewarm.state.lock().push(job(1)));
        assert!(prewarm.state.lock().push(job(2)));
        assert_eq!(prewarm.progress(), (0, 2, 0, 0));

        assert!(prewarm.state.lock().begin(key(1)));
        assert_eq!(prewarm.progress(), (0, 2, 0, 0));

        prewarm.finish(&mut prewarm.state.lock(), key(1), Some(pipeline(101)));
        assert_eq!(prewarm.progress(), (1, 1, 0, 0));

        // Failed compile increments `failed` count without marking compiled.
        assert!(prewarm.state.lock().begin(key(2)));
        prewarm.finish(&mut prewarm.state.lock(), key(2), None);
        assert_eq!(prewarm.progress(), (1, 0, 0, 1));
    }

    #[test]
    fn reset_for_next_title_clears_stopped_flag_and_allows_subsequent_batch_title() {
        const DEVICE: u64 = 0xc00e;
        let prewarm = capped_prewarmer(DEVICE, &Arc::default(), 4, None);
        finish_fake(&prewarm, 1, 1001);
        assert!(prewarm.state.lock().begin(key(9)));
        prewarm.finish(&mut prewarm.state.lock(), key(9), None);
        assert_eq!(prewarm.progress(), (1, 0, 0, 1));

        assert!(prewarm.stop(Duration::from_secs(1)));
        assert!(prewarm.state.lock().stopped);
        assert!(!prewarm.state.lock().push(job(2)));

        prewarm.reset_for_next_title();
        assert!(!prewarm.state.lock().stopped);
        assert_eq!(prewarm.progress(), (0, 0, 0, 0));
        assert!(prewarm.state.lock().push(job(2)));
        assert_eq!(prewarm.progress(), (0, 1, 0, 0));
    }

    #[test]
    fn stop_timeout_skips_blocking_driver_cache_reset() {
        use crate::device::{DynamicStateCaps, ForegroundCompiles, try_reset_after_stop};
        use crate::driver_cache::DriverPipelineCache;
        use crate::graphics_prewarm::GraphicsGplPrewarmer;

        const DEVICE: u64 = 0xc00f;
        let dev = fake_device::new(DEVICE);
        let file = Arc::new(DriverPipelineCache::with_single(
            dev.clone(),
            vk::PipelineCache::null(),
        ));
        let fg = Arc::new(ForegroundCompiles::default());
        let compute = Arc::new(ComputePrewarmer::new(
            dev.clone(),
            Arc::clone(&file),
            Arc::clone(&fg),
            4,
            None,
        ));
        let graphics = Arc::new(GraphicsGplPrewarmer::new(
            dev,
            Arc::clone(&file),
            fg,
            DynamicStateCaps::default(),
            false,
            true,
            4,
            None,
        ));

        // Simulate a worker stuck inside a slow Vulkan driver compile holding `shard.in_use.read()`.
        compute.state.lock().workers = 1;
        let lease = file.lease_shard(1);

        // Must return `false` promptly on timeout instead of deadlocking on `shard.in_use.write()`.
        assert!(!try_reset_after_stop(
            &compute,
            &graphics,
            &file,
            Duration::from_millis(20),
        ));

        // Once the worker exits and releases its shard lease, reset succeeds cleanly.
        drop(lease);
        compute.state.lock().workers = 0;
        assert!(try_reset_after_stop(
            &compute,
            &graphics,
            &file,
            Duration::from_millis(50),
        ));
        assert!(!compute.state.lock().stopped);
    }
}
