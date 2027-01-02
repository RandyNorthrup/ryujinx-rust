// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! Formatless graphics GPL shader libraries compiled ahead of their first draw.
//!
//! Under Vulkan 1.3 dynamic rendering + `VK_EXT_graphics_pipeline_library`, both
//! `PRE_RASTERIZATION_SHADERS` and `FRAGMENT_SHADER` libraries are independent of
//! attachment formats. Pre-warming them during disk shader cache loading and on
//! low-priority background workers eliminates first-draw driver compilation
//! stalls while bounding live handle memory on low-VRAM GPUs. While VRAM is tight, nothing
//! is kept alive, and workers pause for a while after an allocation did not fit.
//!
//! Loading does not wait for programs beyond a time limit, so the workers look up those that
//! arrive later in the driver cache before they compile anything.
//!
//! Nothing here destroys a library while another thread creates a pipeline, and on NVIDIA, no
//! two threads create libraries at once. Vulkan allows both, but NVIDIA's driver (620.85.02,
//! GTX 1650) was seen to crash in one of these threads. [`crate::driver_cache`] has the locks.

use std::cell::RefCell;
use std::collections::{HashMap, HashSet, VecDeque};
use std::hash::Hash;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::{Duration, Instant};

use ash::vk;
use parking_lot::{Condvar, Mutex, MutexGuard};

use crate::compile_gate::{CompileGate, MAX_TURNS, trim_heap_after_compile};
use crate::device::{DynamicStateCaps, Eds3Features, ForegroundCompiles};
use crate::driver_cache::{CheckpointTimer, DriverPipelineCache, PsoWork};
use crate::pipeline_cache::{
    GplFragShaderKey, GplPreRastKey, StencilOpKey, build_gpl_frag_shader_library_formatless,
    build_gpl_pre_rast_library_formatless, shader_stage_to_vk,
};
use crate::program::CompressedSpirv;

/// Maximum number of prewarmed graphics programs whose live GPL `VkPipeline`
/// handles are kept resident in memory on GPUs with plenty of it; the device
/// passes a lower cap on low-VRAM GPUs. Beyond the cap, the handles that have waited
/// the longest are destroyed, while their shader ISA stays in the driver cache.
pub const MAX_PREWARMED_LIVE_PROGRAMS: usize = 2048;

/// Stack size of background prewarm workers; shader compilers recurse deeply.
const WORKER_STACK_BYTES: usize = 8 * 1024 * 1024;

/// How often a paused worker checks whether the render thread is done compiling.
const FOREGROUND_POLL: Duration = Duration::from_millis(15);

/// How often a worker checks whether there is VRAM again.
const VRAM_POLL: Duration = Duration::from_millis(250);

/// How often a worker that waits for RAM checks whether there is enough of it.
const ROOM_POLL: Duration = Duration::from_millis(500);

/// Pause between two jobs on small CPUs, so workers do not take every idle slot.
const JOB_PAUSE: Duration = Duration::from_millis(4);

/// Pipelines that pile up on the device before a thread waits until they can be destroyed,
/// which are the libraries of 16 programs. During the startup lookup, nobody even tries before.
const PENDING_DESTROY_BATCH: usize = 32;

/// Programs that small CPUs compile first once the startup lookup is over, which are those
/// used first. The rest would keep a core busy for minutes, so other background work does
/// not wait for it.
///
/// GPUs with so little VRAM that fewer libraries than that are kept alive get fewer of
/// them: a first draw has to create most of its libraries again there, even if a worker
/// has compiled them.
const fn small_cpu_eager_programs(max_live_programs: usize) -> usize {
    if max_live_programs < 256 { 128 } else { 256 }
}

/// Like [`small_cpu_eager_programs`], for a slow driver on a larger CPU. A single worker
/// compiles everything there, and each program takes it a multiple of the usual time.
const SLOW_COMPILER_EAGER_PROGRAMS: usize = 64;

/// Number of background workers for a CPU with `threads` hardware threads.
const fn worker_limit(threads: usize) -> usize {
    if threads > 8 { 2 } else { 1 }
}

/// Most workers that a [`CompileGate`] with enough room leads to. GPUs with little VRAM, see
/// [`small_cpu_eager_programs`], get fewer.
const fn max_gated_workers(max_live_programs: usize) -> usize {
    if max_live_programs < 256 {
        2
    } else {
        MAX_TURNS
    }
}

/// A formatless graphics GPL program (`PRE_RASTERIZATION` + `FRAGMENT`, or only the former
/// if it is depth-only) to pre-compile.
#[derive(Clone)]
pub struct GraphicsGplJob {
    /// Monotonic program id (`VulkanProgram::id`).
    pub program_id: u64,
    /// Pipeline layout handle (kept alive by `layout_cache` until teardown).
    pub pipeline_layout: vk::PipelineLayout,
    /// LZ4-compressed per-stage SPIR-V bytes.
    pub(crate) spirv: CompressedSpirv,
    /// Clamped MSAA sample count for the fragment-shader library.
    pub samples: vk::SampleCountFlags,
    /// Whether this program includes both tessellation control and evaluation stages.
    pub has_tcs_tes: bool,
    /// Whether this program includes a fragment stage. Depth-only programs do not.
    pub has_fragment: bool,
    /// Whether the first draw is expected to use the `[-1, 1]` clip depth range. Only
    /// matters where that is not a dynamic state.
    pub negative_one_to_one: bool,
}

impl GraphicsGplJob {
    /// Dedup key `(program_id, samples_raw)`.
    const fn dedup_key(&self) -> (u64, u32) {
        (self.program_id, self.samples.as_raw())
    }

    /// Canonical formatless [`GplPreRastKey`] matching draw-time lookup under
    /// dynamic rendering.
    #[must_use]
    #[allow(clippy::bool_to_int_with_if)] // `u32::from(bool)` is not `const` on MSRV 1.85.
    pub const fn pre_rast_key(&self, caps: DynamicStateCaps) -> GplPreRastKey {
        let dynamic_clip_range =
            (caps.eds3.bits() & Eds3Features::DEPTH_CLIP_NEGATIVE_ONE_TO_ONE.bits()) != 0;
        GplPreRastKey {
            program_id: self.program_id,
            pipeline_layout: self.pipeline_layout,
            render_pass_key: None,
            patch_control_points: 0,
            is_patch_list: self.has_tcs_tes,
            dynamic_rasterizer_discard: caps.eds2 && self.has_fragment,
            viewport_count: if caps.eds1 { 0 } else { 1 },
            negative_one_to_one: !dynamic_clip_range && self.negative_one_to_one,
            polygon_mode_raw: vk::PolygonMode::FILL.as_raw(),
            cull_mode_raw: vk::CullModeFlags::NONE.as_raw(),
            front_face_raw: vk::FrontFace::COUNTER_CLOCKWISE.as_raw(),
            depth_clamp: false,
            depth_bias_enable: false,
            line_width_bits: 1.0f32.to_bits(),
        }
    }

    /// Canonical formatless [`GplFragShaderKey`] matching draw-time lookup under
    /// dynamic rendering, or `None` without a fragment stage.
    #[must_use]
    pub const fn frag_shader_key(&self) -> Option<GplFragShaderKey> {
        if !self.has_fragment {
            return None;
        }
        let zero_stencil = StencilOpKey {
            fail_op: vk::StencilOp::KEEP.as_raw(),
            pass_op: vk::StencilOp::KEEP.as_raw(),
            depth_fail_op: vk::StencilOp::KEEP.as_raw(),
            compare_op: vk::CompareOp::ALWAYS.as_raw(),
        };
        Some(GplFragShaderKey {
            program_id: self.program_id,
            pipeline_layout: self.pipeline_layout,
            samples: self.samples,
            has_fragment: true,
            legacy_render_pass_key: None,
            depth_test: false,
            depth_write: false,
            depth_compare_raw: vk::CompareOp::ALWAYS.as_raw(),
            stencil_test: false,
            stencil_front: zero_stencil,
            stencil_back: zero_stencil,
            alpha_to_coverage_enable: false,
            alpha_to_one_enable: false,
        })
    }
}

/// Whether every library of a program was created. Without a fragment stage, there is no
/// `fs_key`, and the pre-rasterization library is all there is.
const fn has_all_libraries(
    pre_pipe: Option<vk::Pipeline>,
    fs_key: Option<&GplFragShaderKey>,
    fs_pipe: Option<vk::Pipeline>,
) -> bool {
    pre_pipe.is_some() && (fs_key.is_none() || fs_pipe.is_some())
}

/// Add a library to those that are `ready` for their first draw. If that makes more than
/// `max_live` of them, those that have waited the longest go to `to_destroy`.
///
/// `order` has the key of each ready library once, the oldest first. The keys of claimed
/// libraries stay in it until they are the oldest or there are too many of them, so that
/// a claim does not have to search for its key.
fn insert_ready_bounded<K: Clone + Eq + Hash>(
    ready: &mut HashMap<K, vk::Pipeline>,
    order: &mut VecDeque<K>,
    key: K,
    pipeline: vk::Pipeline,
    max_live: usize,
    to_destroy: &mut Vec<vk::Pipeline>,
) {
    if max_live == 0 {
        to_destroy.push(pipeline);
        return;
    }
    to_destroy.extend(ready.insert(key.clone(), pipeline));
    // Only then can `key` be in there already, which would make the new library look old.
    if order.len() >= ready.len() {
        order.retain(|other| *other != key);
    }
    order.push_back(key);
    while ready.len() > max_live {
        let Some(oldest) = order.pop_front() else {
            break;
        };
        to_destroy.extend(ready.remove(&oldest));
    }
    if order.len() > max_live * 2 + 64 {
        order.retain(|key| ready.contains_key(key));
    }
}

#[derive(Default)]
struct GraphicsPrewarmState {
    /// Jobs no worker has started yet, by program ID, which is the order in which the
    /// game first used them.
    queue: VecDeque<GraphicsGplJob>,
    /// Jobs in the same order that are only started while `queue` is empty, see
    /// [`small_cpu_eager_programs`].
    leftover: VecDeque<GraphicsGplJob>,
    /// Set on small CPUs and for slow drivers once the startup lookup is over: from then
    /// on, new jobs only go to `queue` as long as `eager_budget_remaining` lasts.
    startup_lookup_finished: bool,
    /// Jobs that may still be added to `queue` after the startup lookup.
    eager_budget_remaining: usize,
    /// `(program_id, samples_raw)` of jobs that were queued without a look into the driver
    /// cache. Those that are no longer queued do not matter anymore.
    to_look_up: VecDeque<(u64, u32)>,
    /// Programs whose libraries the driver cache already had at startup.
    found_at_startup: usize,
    /// Programs whose libraries the workers found in the driver cache since that was last
    /// logged.
    found_later: usize,
    /// When to save the driver cache next.
    checkpoint: CheckpointTimer,
    /// `(program_id, samples_raw)` currently being compiled on any thread.
    compiling: HashSet<(u64, u32)>,
    /// `(program_id, samples_raw)` already compiled (even if live handles were
    /// dropped due to `max_live_programs` or `trim_live_handles`).
    compiled: HashSet<(u64, u32)>,
    /// Ready formatless `PRE_RASTERIZATION_SHADERS` libraries awaiting first draw.
    ready_pre: HashMap<GplPreRastKey, vk::Pipeline>,
    /// Ready formatless `FRAGMENT_SHADER` libraries awaiting first draw.
    ready_fs: HashMap<GplFragShaderKey, vk::Pipeline>,
    /// Keys of `ready_pre`, the oldest first, see [`insert_ready_bounded`].
    ready_pre_order: VecDeque<GplPreRastKey>,
    /// Keys of `ready_fs`, the oldest first, see [`insert_ready_bounded`].
    ready_fs_order: VecDeque<GplFragShaderKey>,
    /// Libraries that nobody can claim anymore, until
    /// [`GraphicsGplPrewarmer::destroy_pending`] gets to them.
    pending_destroy: Vec<vk::Pipeline>,
    /// Programs evicted while their libraries were compiling.
    deleted: HashSet<u64>,
    /// Running worker threads.
    workers: usize,
    /// Number of real GPL compiles (not cache-only lookups) that failed to build all libraries.
    failed: u32,
    /// Set at teardown: nothing new is started or kept.
    stopped: bool,
    /// Programs whose unused libraries may stay alive; 0 keeps none.
    max_live_programs: usize,
}

impl GraphicsPrewarmState {
    fn new(max_live_programs: usize) -> Self {
        Self {
            max_live_programs,
            ..Self::default()
        }
    }

    /// Reserve `key` for the calling thread to compile. Returns `false` if already
    /// done, under way, or stopped.
    fn begin(&mut self, key: (u64, u32)) -> bool {
        if self.stopped || self.compiled.contains(&key) || self.compiling.contains(&key) {
            return false;
        }
        self.compiling.insert(key);
        self.remove_queued(|job| job.dedup_key() == key);
        true
    }

    /// Whether any job has not been started.
    fn has_queued(&self) -> bool {
        !self.queue.is_empty() || !self.leftover.is_empty()
    }

    /// Drop all jobs that match and have not been started.
    fn remove_queued(&mut self, matches: impl Fn(&GraphicsGplJob) -> bool) {
        self.queue.retain(|job| !matches(job));
        self.leftover.retain(|job| !matches(job));
    }

    /// Leave only the first `budget` jobs in `queue`, now that the startup lookup is over.
    /// Those added later count too. The loader queues most programs only then.
    fn limit_eager_jobs(&mut self, budget: usize) {
        let mut later = self.queue.split_off(budget.min(self.queue.len()));
        self.leftover.append(&mut later);
        self.startup_lookup_finished = true;
        self.eager_budget_remaining = budget.saturating_sub(self.queue.len());
    }

    /// Queue `job` unless already compiled, compiling, queued, or stopped.
    fn push(&mut self, job: GraphicsGplJob) -> bool {
        let key = job.dedup_key();
        let known = self.stopped
            || self.compiled.contains(&key)
            || self.compiling.contains(&key)
            || self
                .queue
                .iter()
                .chain(&self.leftover)
                .any(|queued| queued.dedup_key() == key);
        if !known {
            let queue = if self.startup_lookup_finished && self.eager_budget_remaining == 0 {
                &mut self.leftover
            } else {
                self.eager_budget_remaining = self.eager_budget_remaining.saturating_sub(1);
                &mut self.queue
            };
            let mut queued = queue.iter();
            let later = queued.position(|queued| queued.program_id > job.program_id);
            queue.insert(later.unwrap_or(queue.len()), job);
        }
        !known
    }

    /// Start the first queued job, or the first one left over if there is none.
    fn next_job(&mut self) -> Option<GraphicsGplJob> {
        let job = self
            .queue
            .pop_front()
            .or_else(|| self.leftover.pop_front())?;
        self.compiling.insert(job.dedup_key());
        Some(job)
    }

    /// Start the first queued job that the driver cache may already have, and tell whether
    /// it counts towards the eager budget.
    fn next_look_up(&mut self) -> Option<(GraphicsGplJob, bool)> {
        while let Some(key) = self.to_look_up.pop_front() {
            let take = |queue: &mut VecDeque<GraphicsGplJob>| {
                let index = queue.iter().position(|job| job.dedup_key() == key)?;
                queue.remove(index)
            };
            let eager = take(&mut self.queue).map(|job| (job, true));
            let taken = eager.or_else(|| take(&mut self.leftover).map(|job| (job, false)));
            if taken.is_some() {
                self.compiling.insert(key);
                return taken;
            }
        }
        None
    }

    /// Record the outcome of compiling `job`. Returns any pipeline handles the
    /// caller must destroy immediately (because the program was evicted, the
    /// prewarmer stopped, a duplicate existed, or newer ones took their place under the
    /// live handle cap). If `keep_alive` is not set, that is every unclaimed one.
    fn finish(
        &mut self,
        dedup_key: (u64, u32),
        pre_key: GplPreRastKey,
        pre_pipe: Option<vk::Pipeline>,
        fs_key: Option<GplFragShaderKey>,
        fs_pipe: Option<vk::Pipeline>,
        keep_alive: bool,
    ) -> Vec<vk::Pipeline> {
        self.compiling.remove(&dedup_key);
        let program_id = dedup_key.0;
        let still_compiling_program = self.compiling.iter().any(|&(pid, _)| pid == program_id);
        let deleted = if still_compiling_program {
            self.deleted.contains(&program_id)
        } else {
            self.deleted.remove(&program_id)
        };
        let mut to_destroy = Vec::new();
        if deleted || self.stopped {
            if let Some(p) = pre_pipe {
                to_destroy.push(p);
            }
            if let Some(p) = fs_pipe {
                to_destroy.push(p);
            }
            return to_destroy;
        }
        if has_all_libraries(pre_pipe, fs_key.as_ref(), fs_pipe) {
            self.compiled.insert(dedup_key);
        }
        if !keep_alive {
            to_destroy.extend(pre_pipe);
            to_destroy.extend(fs_pipe);
            to_destroy.extend(self.take_ready());
            return to_destroy;
        }
        if let Some(p) = pre_pipe {
            insert_ready_bounded(
                &mut self.ready_pre,
                &mut self.ready_pre_order,
                pre_key,
                p,
                self.max_live_programs,
                &mut to_destroy,
            );
        }
        if let Some((fs_key, p)) = fs_key.zip(fs_pipe) {
            insert_ready_bounded(
                &mut self.ready_fs,
                &mut self.ready_fs_order,
                fs_key,
                p,
                self.max_live_programs,
                &mut to_destroy,
            );
        }
        to_destroy
    }

    /// Forget a deleted program and return its unused prewarmed libraries.
    fn evict(&mut self, program_id: u64) -> Vec<vk::Pipeline> {
        self.remove_queued(|job| job.program_id == program_id);
        self.compiled.retain(|&(pid, _)| pid != program_id);
        if self.compiling.iter().any(|&(pid, _)| pid == program_id) {
            self.deleted.insert(program_id);
        }
        let mut evicted = Vec::new();
        self.ready_pre.retain(|key, &mut pipeline| {
            let keep = key.program_id != program_id;
            if !keep {
                evicted.push(pipeline);
            }
            keep
        });
        self.ready_fs.retain(|key, &mut pipeline| {
            let keep = key.program_id != program_id;
            if !keep {
                evicted.push(pipeline);
            }
            keep
        });
        self.ready_pre_order
            .retain(|key| key.program_id != program_id);
        self.ready_fs_order
            .retain(|key| key.program_id != program_id);
        evicted
    }

    /// Take every library that is still waiting for its first draw. The programs
    /// stay `compiled`, so they are not queued again.
    fn take_ready(&mut self) -> Vec<vk::Pipeline> {
        self.ready_pre_order.clear();
        self.ready_fs_order.clear();
        let pre = self.ready_pre.drain().map(|(_, pipeline)| pipeline);
        let fs = self.ready_fs.drain().map(|(_, pipeline)| pipeline);
        pre.chain(fs).collect()
    }
}

/// Compiles formatless graphics GPL shader libraries ahead of their first draw
/// and hands them to `PipelineCacheStore` in O(1).
///
/// Workers only hold on to this type, never to the `VulkanDevice` that owns it.
/// The device calls [`Self::stop`] before destroying `layout_cache` or the driver caches.
pub struct GraphicsGplPrewarmer {
    device: ash::Device,
    /// The caches that everything is compiled against.
    file: Arc<DriverPipelineCache>,
    foreground: Arc<ForegroundCompiles>,
    caps: DynamicStateCaps,
    fill_non_solid: bool,
    enabled: bool,
    /// Limits how many background workers compile at a time across all prewarmers. Only
    /// set on small CPUs and for slow drivers.
    bg_compile_gate: Option<Arc<CompileGate>>,
    state: Mutex<GraphicsPrewarmState>,
    changed: Condvar,
    /// Workers that wait for enough RAM, which may take the whole session. Only changes
    /// while `state` is locked.
    sleeping_workers: AtomicUsize,
    /// Number of libraries awaiting their first draw, so that allocations can tell without
    /// a lock whether there is anything to trim. Only changes while `state` is locked.
    live_handles: AtomicUsize,
}

/// The pre-rasterization and the fragment library of a job, and those that a lookup found
/// although others were missing, which have to be destroyed.
type Libraries = (
    Option<vk::Pipeline>,
    Option<vk::Pipeline>,
    Vec<vk::Pipeline>,
);

/// What a worker does with a job.
enum Task<'a> {
    /// Compile it, holding the turn at the [`CompileGate`] if there is one.
    Compile(Option<MutexGuard<'a, ()>>),
    /// Only see whether the driver cache has it.
    LookUp {
        /// Whether it counts towards the eager budget.
        is_eager: bool,
    },
}

/// RAII guard for a running background worker thread so panics still clean up
/// `workers` and wake `stop()`.
struct Worker<'a> {
    prewarm: &'a GraphicsGplPrewarmer,
    state: MutexGuard<'a, GraphicsPrewarmState>,
    compiling: Option<(u64, u32)>,
}

impl Drop for Worker<'_> {
    fn drop(&mut self) {
        if let Some(key) = self.compiling.take() {
            self.state.compiling.remove(&key);
            let pid = key.0;
            if !self.state.compiling.iter().any(|&(p, _)| p == pid) {
                self.state.deleted.remove(&pid);
            }
        }
        self.state.workers -= 1;
        self.prewarm.changed.notify_all();
    }
}

#[allow(clippy::significant_drop_tightening)]
impl GraphicsGplPrewarmer {
    /// Create a prewarmer without spawning any worker threads yet.
    ///
    /// At most `max_live_programs` programs keep their unused libraries alive.
    /// Workers of all prewarmers sharing `bg_compile_gate` take turns compiling.
    #[must_use]
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn new(
        device: ash::Device,
        file: Arc<DriverPipelineCache>,
        foreground: Arc<ForegroundCompiles>,
        caps: DynamicStateCaps,
        fill_non_solid: bool,
        enabled: bool,
        max_live_programs: usize,
        bg_compile_gate: Option<Arc<CompileGate>>,
    ) -> Self {
        Self {
            device,
            file,
            foreground,
            caps,
            fill_non_solid,
            enabled,
            bg_compile_gate,
            state: Mutex::new(GraphicsPrewarmState::new(max_live_programs)),
            changed: Condvar::new(),
            sleeping_workers: AtomicUsize::new(0),
            live_handles: AtomicUsize::new(0),
        }
    }

    /// Whether dynamic rendering + GPL are both enabled on this device.
    #[must_use]
    pub(crate) const fn is_enabled(&self) -> bool {
        self.enabled
    }

    /// Queue `job` on a lowered-priority background worker (yielding to
    /// foreground renders), spawning a worker unless [`Self::max_workers`] is reached. It
    /// is only compiled if the driver cache does not have it.
    pub(crate) fn enqueue(self: &Arc<Self>, job: GraphicsGplJob) {
        if !self.enabled {
            return;
        }
        let key = job.dedup_key();
        let mut state = self.state.lock();
        if !state.push(job) {
            return;
        }
        if self.file.can_look_up() {
            state.to_look_up.push_back(key);
            // Workers that wait for enough RAM can do that meanwhile.
            self.changed.notify_all();
        }
        self.start_worker(&mut state);
    }

    /// Number of workers that may run: [`worker_limit`], or as many as the [`CompileGate`]
    /// has room for, up to [`max_gated_workers`].
    fn max_workers(&self, state: &GraphicsPrewarmState) -> usize {
        // A second one would only wait, for its turn with a slow driver, or else in
        // `lock_gpl_compile_for`, where it would keep a compute worker from that turn.
        if self.has_slow_compiler() || self.file.serializes_gpl() {
            return 1;
        }
        let vram = self.file.vram();
        let single = vram.is_tight_for_transient(Instant::now(), false);
        let target = self
            .bg_compile_gate()
            .map_or(1, |gate| gate.target_workers(single));
        worker_limit(std::thread::available_parallelism().map_or(1, usize::from))
            .max(target.min(max_gated_workers(state.max_live_programs)))
    }

    /// Start a worker unless there are enough already or nothing is queued.
    fn start_worker(self: &Arc<Self>, state: &mut GraphicsPrewarmState) {
        if !state.has_queued() || state.workers >= self.max_workers(state) {
            return;
        }
        let worker = Arc::clone(self);
        if std::thread::Builder::new()
            .name("Ryujinx.VkGfxPre".to_owned())
            .stack_size(WORKER_STACK_BYTES)
            .spawn(move || worker.run())
            .is_ok()
        {
            if state.workers == 0 {
                state.checkpoint = CheckpointTimer::default();
            }
            state.workers += 1;
        }
    }

    /// Compile `job` synchronously on the calling thread unless already compiled
    /// or currently compiling on another thread.
    ///
    /// During the startup lookup, a program that is missing from the driver cache is
    /// queued instead.
    pub(crate) fn compile_now(self: &Arc<Self>, job: &GraphicsGplJob) {
        if !self.enabled {
            return;
        }
        let dedup = job.dedup_key();
        if !self.state.lock().begin(dedup) {
            return;
        }
        let pre_key = job.pre_rast_key(self.caps);
        let fs_key = job.frag_shader_key();
        if !self.file.is_startup_lookup() {
            // Only a lookup discards anything.
            let (pre_pipe, fs_pipe, _) = self.compile(job, &pre_key, fs_key.as_ref(), false);
            self.finish(
                &mut self.state.lock(),
                dedup,
                pre_key,
                pre_pipe,
                fs_key,
                fs_pipe,
            );
            return;
        }
        let libraries = self.compile(job, &pre_key, fs_key.as_ref(), true);
        let mut state = self.state.lock();
        let found = self.finish_look_up(&mut state, job, libraries, false);
        state.found_at_startup += usize::from(found);
        // The lookup may have ended meanwhile, and with it the start of the workers.
        if !self.file.is_startup_lookup() {
            self.start_worker(&mut state);
        }
    }

    /// Start to compile what the startup lookup did not find.
    pub(crate) fn finish_startup_lookup(self: &Arc<Self>) {
        let mut state = self.state.lock();
        if state.stopped {
            tracing::info!(
                kind = "graphics",
                "Startup pre-warm skipped due to shutdown."
            );
            return;
        }
        let is_small_cpu = self
            .bg_compile_gate()
            .is_some_and(CompileGate::is_small_cpu);
        if is_small_cpu {
            let budget = small_cpu_eager_programs(state.max_live_programs);
            state.limit_eager_jobs(budget);
        } else if self.has_slow_compiler() {
            state.limit_eager_jobs(SLOW_COMPILER_EAGER_PROGRAMS);
        }
        tracing::info!(
            "Found {} graphics programs in the driver cache, compiling {} missing ones in the background, and then {} more.",
            state.found_at_startup,
            state.queue.len(),
            state.leftover.len()
        );
        drop(state);
        // The render thread may be the one that ends the lookup, so it does not wait for the
        // compute workers, which have started by now.
        self.destroy_pending(false);
        self.start_worker(&mut self.state.lock());
    }

    /// Claim a prewarmed formatless `PRE_RASTERIZATION_SHADERS` library in O(1).
    #[must_use]
    pub(crate) fn claim_pre_rast(&self, key: &GplPreRastKey) -> Option<vk::Pipeline> {
        if !self.enabled {
            return None;
        }
        let mut state = self.state.lock();
        let ready = state.ready_pre.remove(key);
        if ready.is_none() {
            // Foreground render thread is about to compile this program; drop
            // any unstarted duplicate job from the background queue.
            state.remove_queued(|job| job.program_id == key.program_id);
        } else {
            self.sync_live_handles(&state);
        }
        ready
    }

    /// Claim a prewarmed formatless `FRAGMENT_SHADER` library in O(1). There is none
    /// without a fragment stage.
    #[must_use]
    pub(crate) fn claim_frag_shader(&self, key: &GplFragShaderKey) -> Option<vk::Pipeline> {
        if !self.enabled || !key.has_fragment {
            return None;
        }
        let mut state = self.state.lock();
        let ready = state.ready_fs.remove(key);
        if ready.is_none() {
            state.remove_queued(|job| {
                job.program_id == key.program_id && job.samples == key.samples
            });
        } else {
            self.sync_live_handles(&state);
        }
        ready
    }

    /// Forget a deleted program and return its unused prewarmed libraries for
    /// deferred destruction.
    #[must_use]
    pub(crate) fn evict(&self, program_id: u64) -> Vec<vk::Pipeline> {
        if !self.enabled {
            return Vec::new();
        }
        let mut state = self.state.lock();
        let evicted = state.evict(program_id);
        self.sync_live_handles(&state);
        evicted
    }

    /// Destroy all unclaimed prewarmed libraries to give their VRAM back, and
    /// return how many there were. Their ISA stays in the driver cache.
    ///
    /// The render thread calls this, so it never waits for a compile. If there is one, the
    /// libraries are destroyed once it has finished.
    pub(crate) fn trim_live_handles(&self) -> usize {
        let mut state = self.state.lock();
        let unused = state.take_ready();
        let count = unused.len();
        state.pending_destroy.extend(unused);
        self.sync_live_handles(&state);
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
    /// This only waits once there is a whole batch: a compute shader that is being compiled
    /// can take seconds.
    fn drain_pending(&self, state: &mut MutexGuard<'_, GraphicsPrewarmState>) {
        let pending = state.pending_destroy.len() + self.file.pending_pipeline_destroys();
        let is_batch = pending >= PENDING_DESTROY_BATCH;
        if pending > 0 && (is_batch || !self.file.is_startup_lookup()) {
            MutexGuard::unlocked(state, || self.destroy_pending(is_batch));
        }
    }

    /// Returns `(compiled_count, pending_count, live_workers, failed_count)` for progress reporting.
    #[must_use]
    pub(crate) fn progress(&self) -> (usize, usize, usize, u32) {
        let state = self.state.lock();
        (
            state.compiled.len(),
            state.queue.len() + state.leftover.len() + state.compiling.len(),
            state.workers,
            state.failed,
        )
    }

    /// Resets per-title state and clears `stopped` so the prewarmer can be reused
    /// for another title in an offline batch. Call [`Self::stop`] first.
    pub(crate) fn reset_for_next_title(&self) {
        {
            let mut state = self.state.lock();
            state.queue.clear();
            state.leftover.clear();
            state.startup_lookup_finished = false;
            state.eager_budget_remaining = 0;
            state.to_look_up.clear();
            state.found_at_startup = 0;
            state.found_later = 0;
            state.checkpoint = CheckpointTimer::default();
            state.compiling.clear();
            state.compiled.clear();
            let unused = state.take_ready();
            state.pending_destroy.extend(unused);
            state.deleted.clear();
            state.failed = 0;
            state.stopped = false;
            self.sync_live_handles(&state);
        }
        self.destroy_pending(true);
    }

    /// Whether [`Self::trim_live_handles`] has anything to destroy. Takes no lock.
    #[must_use]
    pub(crate) fn has_live_handles(&self) -> bool {
        self.live_handles.load(Ordering::Relaxed) > 0
    }

    /// Update what [`Self::has_live_handles`] tells after `state` has changed.
    fn sync_live_handles(&self, state: &GraphicsPrewarmState) {
        let live = state.ready_pre.len() + state.ready_fs.len();
        self.live_handles.store(live, Ordering::Relaxed);
    }

    /// Whether any background worker is currently active, or has a pending
    /// cache lookup to wake up for. Workers that only wait for enough RAM are
    /// not active, so that what is compiled by then gets saved.
    #[must_use]
    pub(crate) fn has_active_workers(&self) -> bool {
        let state = self.state.lock();
        state.workers > self.sleeping_workers.load(Ordering::Relaxed)
            || (state.workers > 0 && !state.to_look_up.is_empty())
    }

    /// Whether workers still have programs to compile that are not left over. Those that
    /// wait for enough RAM do not count, as in [`Self::has_active_workers`].
    #[must_use]
    pub(crate) fn has_eager_work(&self) -> bool {
        let state = self.state.lock();
        state.workers > self.sleeping_workers.load(Ordering::Relaxed) && !state.queue.is_empty()
    }

    /// Limits how many background workers compile at a time across all prewarmers, if
    /// that is necessary on this host.
    #[must_use]
    pub(crate) fn bg_compile_gate(&self) -> Option<&CompileGate> {
        self.bg_compile_gate.as_deref()
    }

    /// Whether the driver compiles so slowly that one worker at a time has to do.
    fn has_slow_compiler(&self) -> bool {
        self.bg_compile_gate()
            .is_some_and(CompileGate::limits_storms)
    }

    /// Drop all queued jobs, destroy unused prewarmed libraries, and start
    /// nothing new. In-flight compiles continue and clean up when finished.
    pub(crate) fn cancel(&self) {
        let mut state = self.state.lock();
        state.stopped = true;
        state.queue.clear();
        state.leftover.clear();
        state.to_look_up.clear();
        let unused = state.take_ready();
        state.pending_destroy.extend(unused);
        self.sync_live_handles(&state);
        self.changed.notify_all();
        drop(state);
        self.destroy_pending(false);
    }

    /// [`Self::cancel`], then wait up to `timeout` for workers to exit.
    ///
    /// Returns `false` if a worker is still inside a driver compile.
    pub(crate) fn stop(&self, timeout: Duration) -> bool {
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
        let unused = state.take_ready();
        state.pending_destroy.extend(unused);
        self.sync_live_handles(&state);
        drop(state);
        // The compute workers may still be stuck in a compile. The device destroys what is
        // left once they are done.
        self.destroy_pending(false);
        true
    }

    /// Background worker loop: compile queued jobs while yielding to foreground compiles.
    fn run(self: &Arc<Self>) {
        ryujinx_common::system_interop::lower_current_thread_priority();
        let mut worker = Worker {
            prewarm: self,
            state: self.state.lock(),
            compiling: None,
        };
        loop {
            while let Some((job, task)) = self.next_job(&mut worker.state) {
                let dedup = job.dedup_key();
                let pre_key = job.pre_rast_key(self.caps);
                let fs_key = job.frag_shader_key();
                worker.compiling = Some(dedup);
                let turn = match task {
                    Task::Compile(turn) => turn,
                    Task::LookUp { is_eager } => {
                        let libraries = MutexGuard::unlocked(&mut worker.state, || {
                            self.compile(&job, &pre_key, fs_key.as_ref(), true)
                        });
                        worker.compiling = None;
                        let state = &mut worker.state;
                        let found = self.finish_look_up(state, &job, libraries, is_eager);
                        state.found_later += usize::from(found);
                        log_found_later(state);
                        continue;
                    }
                };
                let (pre_pipe, fs_pipe, _) = MutexGuard::unlocked(&mut worker.state, || {
                    let started = Instant::now();
                    let compiled = self.compile(&job, &pre_key, fs_key.as_ref(), false);
                    let stats = self.file.stats();
                    stats.record(PsoWork::GfxBackground, started.elapsed());
                    drop(turn);
                    trim_heap_after_compile();
                    compiled
                });
                worker.compiling = None;
                self.finish(&mut worker.state, dedup, pre_key, pre_pipe, fs_key, fs_pipe);
                if worker.state.checkpoint.is_due(Instant::now()) && !worker.state.stopped {
                    let done = MutexGuard::unlocked(&mut worker.state, || self.file.checkpoint());
                    let interval = self.file.save_interval();
                    worker
                        .state
                        .checkpoint
                        .restart(Instant::now(), done, interval);
                }
                // There may be room for another worker by now.
                self.start_worker(&mut worker.state);
                self.pause(&mut worker.state);
            }
            if worker.state.workers > 1 || worker.state.stopped || !self.file.has_unsaved() {
                break;
            }
            MutexGuard::unlocked(&mut worker.state, || self.file.save_if_due());
            if !worker.state.has_queued() {
                break;
            }
        }
    }

    /// Start the first queued job once the render thread is not compiling anything, no
    /// allocation failed for lack of VRAM lately and, on small CPUs, there is enough RAM
    /// and it is this worker's turn at the [`CompileGate`]. The guard in the returned task
    /// has to be dropped as soon as the job is compiled.
    ///
    /// Jobs that the driver cache may already have come first. They need neither RAM nor a
    /// turn, because they are only looked up.
    fn next_job(
        &self,
        state: &mut MutexGuard<'_, GraphicsPrewarmState>,
    ) -> Option<(GraphicsGplJob, Task<'_>)> {
        loop {
            while state.has_queued() && !state.stopped && self.foreground.is_busy() {
                self.changed.wait_for(state, FOREGROUND_POLL);
            }
            if state.stopped || !state.has_queued() {
                return None;
            }
            // The game needs the VRAM now. What it draws meanwhile is compiled on demand.
            if self.file.vram().is_exhausted(Instant::now()) {
                self.changed.wait_for(state, VRAM_POLL);
                continue;
            }
            if let Some((job, is_eager)) = state.next_look_up() {
                return Some((job, Task::LookUp { is_eager }));
            }
            let Some(gate) = &self.bg_compile_gate else {
                return state.next_job().map(|job| (job, Task::Compile(None)));
            };
            if !self.has_ram_or_waited(state, gate) {
                continue;
            }
            // Nothing is kept alive while VRAM is tight, see `finish_unrecorded`, so what is
            // compiled then hardly needs any.
            let vram = self.file.vram();
            let single = gate.limits_storms() || vram.is_tight_for_transient(Instant::now(), false);
            // The job stays queued meanwhile, so a draw can still take it over.
            let turn = MutexGuard::unlocked(state, || gate.try_turn(FOREGROUND_POLL, single));
            if turn.is_some()
                && !state.stopped
                && !self.foreground.is_busy()
                && state.to_look_up.is_empty()
            {
                return state.next_job().map(|job| (job, Task::Compile(turn)));
            }
        }
    }

    /// Whether there is enough RAM to compile anything ahead of its first draw. If not,
    /// this returns `false` once there is, once nothing is left to compile, or once there
    /// is something to look up.
    fn has_ram_or_waited(
        &self,
        state: &mut MutexGuard<'_, GraphicsPrewarmState>,
        gate: &CompileGate,
    ) -> bool {
        // Draws need `state`, so do not hold on to it while memory is given back to the OS.
        let has_room = |state: &mut MutexGuard<'_, GraphicsPrewarmState>| {
            MutexGuard::unlocked(state, || gate.has_bg_ram_room())
        };
        if has_room(state) {
            return true;
        }
        self.sleeping_workers.fetch_add(1, Ordering::Relaxed);
        while state.has_queued() && state.to_look_up.is_empty() && !state.stopped {
            self.changed.wait_for(state, ROOM_POLL);
            if has_room(state) {
                break;
            }
        }
        self.sleeping_workers.fetch_sub(1, Ordering::Relaxed);
        false
    }

    /// Leave the CPU to the game for a moment before the next job on small CPUs. How long
    /// depends on the load of the host if that job is left over.
    fn pause(&self, state: &mut MutexGuard<'_, GraphicsPrewarmState>) {
        let Some(gate) = &self.bg_compile_gate else {
            return;
        };
        if state.has_queued() && !state.stopped && !self.foreground.is_busy() {
            let pause = if state.queue.is_empty() {
                gate.leftover_pause()
            } else {
                JOB_PAUSE
            };
            MutexGuard::unlocked(state, || std::thread::sleep(pause));
        }
    }

    /// Record the libraries that were compiled for a job. Unlocks `state` while it destroys
    /// those that are not kept.
    fn finish(
        &self,
        state: &mut MutexGuard<'_, GraphicsPrewarmState>,
        dedup_key: (u64, u32),
        pre_key: GplPreRastKey,
        pre_pipe: Option<vk::Pipeline>,
        fs_key: Option<GplFragShaderKey>,
        fs_pipe: Option<vk::Pipeline>,
    ) {
        for _library in pre_pipe.iter().chain(&fs_pipe) {
            self.file.record_program_compiled(dedup_key.0);
        }
        if !has_all_libraries(pre_pipe, fs_key.as_ref(), fs_pipe)
            && !state.stopped
            && !state.deleted.contains(&dedup_key.0)
        {
            state.failed = state.failed.saturating_add(1);
        }
        self.finish_unrecorded(state, dedup_key, pre_key, pre_pipe, fs_key, fs_pipe);
        self.drain_pending(state);
    }

    /// Like [`Self::finish`], for a job that was only looked up, with what `compile`
    /// returned for it. Returns whether the driver cache has it. If not, it is queued again.
    fn finish_look_up(
        &self,
        state: &mut MutexGuard<'_, GraphicsPrewarmState>,
        job: &GraphicsGplJob,
        (pre_pipe, fs_pipe, half_discarded): Libraries,
        is_eager: bool,
    ) -> bool {
        let pre_key = job.pre_rast_key(self.caps);
        let fs_key = job.frag_shader_key();
        let found = has_all_libraries(pre_pipe, fs_key.as_ref(), fs_pipe);
        let missing = !found && !state.deleted.contains(&job.program_id);
        state.pending_destroy.extend(half_discarded);
        self.finish_unrecorded(state, job.dedup_key(), pre_key, pre_pipe, fs_key, fs_pipe);
        // Only what has to be compiled uses up the budget.
        state.eager_budget_remaining += usize::from(is_eager);
        if missing {
            state.push(job.clone());
        }
        self.drain_pending(state);
        found
    }

    /// [`Self::finish`] for libraries that were in the driver cache already, so that
    /// there is nothing new to save. Leaves those that are not kept to
    /// [`Self::drain_pending`].
    fn finish_unrecorded(
        &self,
        state: &mut GraphicsPrewarmState,
        dedup_key: (u64, u32),
        pre_key: GplPreRastKey,
        pre_pipe: Option<vk::Pipeline>,
        fs_key: Option<GplFragShaderKey>,
        fs_pipe: Option<vk::Pipeline>,
    ) {
        // The driver cache has the libraries either way, so drop live handles only when free
        // VRAM is genuinely low or an allocation failed — not permanently after texture spill.
        let keep_alive = !self
            .file
            .vram()
            .is_tight_for_transient(Instant::now(), false);
        let unused = state.finish(dedup_key, pre_key, pre_pipe, fs_key, fs_pipe, keep_alive);
        state.pending_destroy.extend(unused);
        self.sync_live_handles(state);
        self.changed.notify_all();
    }

    /// Compile all libraries of `job`, or with `only_look_up` set, get them from the driver
    /// cache if it has all of them. There is no fragment library without an `fs_key`.
    ///
    /// The caller must not hold `state`.
    fn compile(
        &self,
        job: &GraphicsGplJob,
        pre_key: &GplPreRastKey,
        fs_key: Option<&GplFragShaderKey>,
        only_look_up: bool,
    ) -> Libraries {
        let _turn = self.file.lock_gpl_compile_for(job.program_id);
        let stages = job.spirv.decompress_stages();
        let mut created_modules: Vec<vk::ShaderModule> = Vec::with_capacity(stages.len());
        let mut pre_stages: Vec<(vk::ShaderStageFlags, vk::ShaderModule)> = Vec::new();
        let mut fs_module: Option<vk::ShaderModule> = None;

        for (stage, bytes) in stages {
            let flag = shader_stage_to_vk(stage);
            if flag == vk::ShaderStageFlags::COMPUTE {
                continue;
            }
            if !job.has_tcs_tes
                && matches!(
                    flag,
                    vk::ShaderStageFlags::TESSELLATION_CONTROL
                        | vk::ShaderStageFlags::TESSELLATION_EVALUATION
                )
            {
                continue;
            }
            if bytes.len() < 20 || bytes.len() % 4 != 0 {
                destroy_temp_modules(&self.device, &created_modules);
                return (None, None, Vec::new());
            }
            let words: Vec<u32> = bytes
                .chunks_exact(4)
                .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                .collect();
            let info = vk::ShaderModuleCreateInfo::default().code(&words);
            // SAFETY: valid SPIR-V words; destroyed immediately after library creation below.
            let Ok(module) = (unsafe { self.device.create_shader_module(&info, None) }) else {
                destroy_temp_modules(&self.device, &created_modules);
                return (None, None, Vec::new());
            };
            created_modules.push(module);
            if flag == vk::ShaderStageFlags::FRAGMENT {
                fs_module = Some(module);
            } else {
                pre_stages.push((flag, module));
            }
        }

        if pre_stages.is_empty() || fs_module.is_some() != fs_key.is_some() {
            destroy_temp_modules(&self.device, &created_modules);
            return (None, None, Vec::new());
        }
        let fragment = fs_key.zip(fs_module);

        let build = |cache, flags| {
            let lib_flags = flags | vk::PipelineCreateFlags::LIBRARY_KHR;
            let pre_pipe = build_gpl_pre_rast_library_formatless(
                &self.device,
                cache,
                lib_flags,
                pre_key,
                &pre_stages,
                self.caps,
                self.fill_non_solid,
            )
            .ok();
            let fs_pipe = fragment.and_then(|(fs_key, module)| {
                build_gpl_frag_shader_library_formatless(
                    &self.device,
                    cache,
                    lib_flags,
                    fs_key,
                    &[module],
                    self.caps,
                )
                .ok()
            });
            (pre_pipe, fs_pipe)
        };
        let half_discarded = RefCell::new(Vec::new());
        let (pre_pipe, fs_pipe) = {
            let _lifecycle = self.file.pipeline_create_guard();
            if only_look_up {
                let flags = vk::PipelineCreateFlags::FAIL_ON_PIPELINE_COMPILE_REQUIRED;
                let found = self.file.look_up(job.program_id, |cache| {
                    let (pre_pipe, fs_pipe) = build(cache, flags);
                    if has_all_libraries(pre_pipe, fs_key, fs_pipe) {
                        return Some((pre_pipe, fs_pipe));
                    }
                    let half = [pre_pipe, fs_pipe].into_iter().flatten();
                    half_discarded.borrow_mut().extend(half);
                    None
                });
                found.unwrap_or_default()
            } else {
                let lease = self.file.lease_shard(job.program_id);
                build(lease.cache(), vk::PipelineCreateFlags::empty())
            }
        };

        // Vulkan spec §10.1: pipelines do not reference shader modules after
        // creation; destroying them immediately frees driver SPIR-V copies.
        destroy_temp_modules(&self.device, &created_modules);
        (pre_pipe, fs_pipe, half_discarded.into_inner())
    }
}

/// Log how many programs the workers found in the driver cache once they have looked all of
/// them up.
fn log_found_later(state: &mut GraphicsPrewarmState) {
    if state.found_later > 0 && state.to_look_up.is_empty() {
        tracing::info!(
            "Found {} more graphics programs in the driver cache after startup, {} are queued.",
            std::mem::take(&mut state.found_later),
            state.queue.len() + state.leftover.len()
        );
    }
}

fn destroy_temp_modules(device: &ash::Device, modules: &[vk::ShaderModule]) {
    for &module in modules {
        // SAFETY: temporary module created inside `compile` and no longer used.
        unsafe { device.destroy_shader_module(module, None) };
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::time::{Duration, Instant};

    use ash::vk::{self, Handle as _};
    use ryujinx_graphics_gal::ShaderStage;

    use super::{
        GraphicsGplJob, GraphicsGplPrewarmer, GraphicsPrewarmState, MAX_PREWARMED_LIVE_PROGRAMS,
        PENDING_DESTROY_BATCH, SLOW_COMPILER_EAGER_PROGRAMS, small_cpu_eager_programs,
    };
    use crate::compile_gate::CompileGate;
    use crate::compute_prewarm::{ComputeJob, ComputePrewarmer, fake_device, touchy_device};
    use crate::device::{DynamicStateCaps, ForegroundCompiles, VulkanDevice};
    use crate::driver_cache::DriverPipelineCache;
    use crate::pipeline_cache::{ComputePipelineKey, NonUabDescriptorLimits, PipelineLayoutKey};

    fn dummy_job(program_id: u64) -> GraphicsGplJob {
        GraphicsGplJob {
            program_id,
            pipeline_layout: vk::PipelineLayout::null(),
            spirv: crate::program::CompressedSpirv::empty(),
            samples: vk::SampleCountFlags::TYPE_1,
            has_tcs_tes: false,
            has_fragment: true,
            negative_one_to_one: true,
        }
    }

    fn fake_pipe(raw: u64) -> vk::Pipeline {
        vk::Pipeline::from_raw(raw)
    }

    #[test]
    fn state_compiles_once_evicts_and_enforces_live_handle_cap() {
        let caps = DynamicStateCaps::default();
        let mut state = GraphicsPrewarmState::new(MAX_PREWARMED_LIVE_PROGRAMS);

        let j1 = dummy_job(1);
        let p1_key = j1.pre_rast_key(caps);
        let f1_key = j1.frag_shader_key();
        assert!(state.push(j1));
        assert!(!state.push(dummy_job(1)), "already queued");
        assert!(state.push(dummy_job(2)));

        let started = state.next_job().expect("job 1");
        assert_eq!(started.program_id, 1);
        let unused = state.finish(
            (1, vk::SampleCountFlags::TYPE_1.as_raw()),
            p1_key,
            Some(fake_pipe(10)),
            f1_key,
            Some(fake_pipe(11)),
            true,
        );
        assert_eq!(unused, Vec::<vk::Pipeline>::new());
        assert!(!state.push(dummy_job(1)), "already compiled");

        // Evict program 1 returns both live handles.
        let mut evicted = state.evict(1);
        evicted.sort_by_key(|p| p.as_raw());
        assert_eq!(evicted, vec![fake_pipe(10), fake_pipe(11)]);

        // Evict while compiling destroys handles on finish.
        let started2 = state.next_job().expect("job 2");
        assert_eq!(started2.program_id, 2);
        assert_eq!(state.evict(2), Vec::<vk::Pipeline>::new());
        let unused2 = state.finish(
            (2, vk::SampleCountFlags::TYPE_1.as_raw()),
            started2.pre_rast_key(caps),
            Some(fake_pipe(20)),
            started2.frag_shader_key(),
            Some(fake_pipe(21)),
            true,
        );
        assert_eq!(unused2, vec![fake_pipe(20), fake_pipe(21)]);

        // Fill up to MAX_PREWARMED_LIVE_PROGRAMS and confirm that the oldest handles are returned for immediate destruction.
        for i in 0..MAX_PREWARMED_LIVE_PROGRAMS {
            let pid = 100 + i as u64;
            let j = dummy_job(pid);
            assert!(state.begin(j.dedup_key()));
            let overflow = state.finish(
                j.dedup_key(),
                j.pre_rast_key(caps),
                Some(fake_pipe(1000 + pid * 2)),
                j.frag_shader_key(),
                Some(fake_pipe(1001 + pid * 2)),
                true,
            );
            assert_eq!(overflow, Vec::<vk::Pipeline>::new());
        }
        let extra = dummy_job(99_999);
        assert!(state.begin(extra.dedup_key()));
        let overflow = state.finish(
            extra.dedup_key(),
            extra.pre_rast_key(caps),
            Some(fake_pipe(500_000)),
            extra.frag_shader_key(),
            Some(fake_pipe(500_001)),
            true,
        );
        assert_eq!(overflow, vec![fake_pipe(1200), fake_pipe(1201)]);
        assert_eq!(state.ready_pre.len(), MAX_PREWARMED_LIVE_PROGRAMS);
        assert_eq!(state.ready_fs.len(), MAX_PREWARMED_LIVE_PROGRAMS);
    }

    /// Record libraries `2 * program_id` and `2 * program_id + 1` in `state` and return
    /// what has to be destroyed for them.
    fn finish_in_state(state: &mut GraphicsPrewarmState, program_id: u64) -> Vec<u64> {
        let caps = DynamicStateCaps::default();
        let job = dummy_job(program_id);
        assert!(state.begin(job.dedup_key()));
        let unused = state.finish(
            job.dedup_key(),
            job.pre_rast_key(caps),
            Some(fake_pipe(program_id * 2)),
            job.frag_shader_key(),
            Some(fake_pipe(program_id * 2 + 1)),
            true,
        );
        unused.into_iter().map(vk::Pipeline::as_raw).collect()
    }

    #[test]
    fn the_libraries_that_waited_the_longest_make_room() {
        let caps = DynamicStateCaps::default();
        let mut state = GraphicsPrewarmState::new(3);
        for program_id in 1..=3 {
            assert_eq!(finish_in_state(&mut state, program_id), [] as [u64; 0]);
        }
        assert_eq!(finish_in_state(&mut state, 4), [2, 3]);
        assert_eq!(finish_in_state(&mut state, 5), [4, 5]);

        // A claim makes room too, and the oldest one left is next.
        assert_eq!(
            state.ready_pre.remove(&dummy_job(3).pre_rast_key(caps)),
            Some(fake_pipe(6))
        );
        assert_eq!(finish_in_state(&mut state, 6), [7]);
        assert_eq!(finish_in_state(&mut state, 7), [8, 9]);

        // So does a deleted program.
        let mut evicted: Vec<_> = state
            .evict(6)
            .into_iter()
            .map(vk::Pipeline::as_raw)
            .collect();
        evicted.sort_unstable();
        assert_eq!(evicted, [12, 13]);
        assert_eq!(finish_in_state(&mut state, 8), [] as [u64; 0]);
        assert_eq!(finish_in_state(&mut state, 9), [10, 11]);

        assert_eq!(state.take_ready().len(), 6);
        assert!(state.ready_pre_order.is_empty() && state.ready_fs_order.is_empty());
    }

    #[test]
    fn a_library_that_comes_back_is_not_the_oldest() {
        let caps = DynamicStateCaps::default();
        let mut state = GraphicsPrewarmState::new(2);
        assert_eq!(finish_in_state(&mut state, 1), [] as [u64; 0]);
        let pre_key = dummy_job(1).pre_rast_key(caps);
        assert_eq!(state.ready_pre.remove(&pre_key), Some(fake_pipe(2)));
        assert_eq!(finish_in_state(&mut state, 2), [] as [u64; 0]);

        // Another sample count of a program shares the pre-rasterization library.
        let multisampled = GraphicsGplJob {
            samples: vk::SampleCountFlags::TYPE_4,
            ..dummy_job(1)
        };
        assert_eq!(multisampled.pre_rast_key(caps), pre_key);
        let finish = |state: &mut GraphicsPrewarmState, pre, fs| {
            state.finish(
                multisampled.dedup_key(),
                multisampled.pre_rast_key(caps),
                Some(fake_pipe(pre)),
                multisampled.frag_shader_key(),
                Some(fake_pipe(fs)),
                true,
            )
        };
        assert_eq!(finish(&mut state, 100, 101), [fake_pipe(3)]);
        assert_eq!(state.ready_pre_order.len(), 2, "listed once");
        assert_eq!(finish_in_state(&mut state, 3), [4, 5], "not 100");

        // It replaces a library that is still waiting.
        assert_eq!(
            finish(&mut state, 200, 201),
            [fake_pipe(100), fake_pipe(101)]
        );
        assert_eq!(state.ready_pre.get(&pre_key), Some(&fake_pipe(200)));
        assert_eq!(finish_in_state(&mut state, 4), [6, 7], "not 200");
    }

    #[test]
    fn keys_of_claimed_libraries_do_not_pile_up() {
        const MAX_LIVE: usize = 4;
        let caps = DynamicStateCaps::default();
        let mut state = GraphicsPrewarmState::new(MAX_LIVE);
        for program_id in 1..=1000 {
            assert_eq!(finish_in_state(&mut state, program_id), [] as [u64; 0]);
            // The oldest one stays unclaimed, so nothing in front of it can be dropped.
            if program_id > 1 {
                let job = dummy_job(program_id);
                let pre_key = job.pre_rast_key(caps);
                let fs_key = job.frag_shader_key().expect("fragment stage");
                assert!(state.ready_pre.remove(&pre_key).is_some());
                assert!(state.ready_fs.remove(&fs_key).is_some());
            }
            assert!(state.ready_pre_order.len() <= MAX_LIVE * 2 + 64);
            assert!(state.ready_fs_order.len() <= MAX_LIVE * 2 + 64);
        }
        assert_eq!(
            state.ready_pre_order.front().map(|key| key.program_id),
            Some(1)
        );
        assert_eq!(
            state.ready_fs_order.front().map(|key| key.program_id),
            Some(1)
        );
    }

    #[test]
    fn depth_only_programs_have_a_single_library() {
        let caps = DynamicStateCaps::default();
        let mut state = GraphicsPrewarmState::new(8);
        let job = GraphicsGplJob {
            has_fragment: false,
            ..dummy_job(1)
        };
        assert!(job.frag_shader_key().is_none());
        let mut finish = |pre_pipe| {
            assert!(state.begin(job.dedup_key()));
            let pre_key = job.pre_rast_key(caps);
            let fs_key = job.frag_shader_key();
            let unused = state.finish(job.dedup_key(), pre_key, pre_pipe, fs_key, None, true);
            assert_eq!(unused, [] as [vk::Pipeline; 0]);
            state.compiled.contains(&job.dedup_key())
        };
        assert!(!finish(None), "failed");
        assert!(finish(Some(fake_pipe(2))));
        assert_eq!((state.ready_pre.len(), state.ready_fs.len()), (1, 0));
        assert_eq!(state.evict(1), [fake_pipe(2)]);

        // One with a fragment stage needs both.
        let job = dummy_job(2);
        assert!(state.begin(job.dedup_key()));
        let pre_pipe = Some(fake_pipe(4));
        let fs_key = job.frag_shader_key();
        state.finish(
            job.dedup_key(),
            job.pre_rast_key(caps),
            pre_pipe,
            fs_key,
            None,
            true,
        );
        assert!(!state.compiled.contains(&job.dedup_key()));
    }

    fn queued(state: &GraphicsPrewarmState) -> Vec<u64> {
        state.queue.iter().map(|job| job.program_id).collect()
    }

    fn leftover(state: &GraphicsPrewarmState) -> Vec<u64> {
        state.leftover.iter().map(|job| job.program_id).collect()
    }

    #[test]
    fn missing_programs_wait_for_ram_and_only_small_cpus_put_some_off() {
        const EAGER: u64 = small_cpu_eager_programs(0) as u64;
        const MISSING: u64 = EAGER + 28;
        // The CPU is busy all the time.
        for is_small_cpu in [Some(true), Some(false), None] {
            let has_memory = Arc::new(AtomicBool::new(false));
            let gate = is_small_cpu.map(|is_small_cpu| {
                let has_memory = Arc::clone(&has_memory);
                let has_memory = move || has_memory.load(Ordering::Relaxed);
                Arc::new(CompileGate::with_memory(is_small_cpu, has_memory))
            });
            let has_gate = gate.is_some();
            let is_small_cpu = is_small_cpu == Some(true);
            let eager = if is_small_cpu { EAGER } else { MISSING };
            let foreground = Arc::new(ForegroundCompiles::default());
            let prewarm = fake_prewarmer(0x6f05, &foreground, 0, gate);
            foreground.begin();
            prewarm.file.begin_startup_lookup();
            // The dummies have no shader stages, so they cannot be found.
            for program_id in (1..=MISSING).rev() {
                prewarm.compile_now(&dummy_job(program_id));
            }
            assert_eq!(prewarm.state.lock().queue.len() as u64, MISSING);
            assert!(!prewarm.has_active_workers() && !prewarm.has_eager_work());

            assert!(prewarm.file.finish_startup_lookup());
            prewarm.finish_startup_lookup();
            assert!(prewarm.has_active_workers() && prewarm.has_eager_work());
            let mut first: Vec<_> = (1..=eager).collect();
            assert_eq!(queued(&prewarm.state.lock()), first);
            let mut others: Vec<_> = (eager + 1..=MISSING).collect();
            assert_eq!(leftover(&prewarm.state.lock()), others);
            let last = dummy_job(MISSING);
            assert!(!prewarm.state.lock().push(last), "queued already");

            // Whatever a draw needs is not compiled twice, no matter where it was queued.
            let last = dummy_job(MISSING);
            assert!(
                prewarm
                    .claim_pre_rast(&last.pre_rast_key(prewarm.caps))
                    .is_none()
            );
            foreground.end();
            if has_gate {
                // A worker that only waits for RAM does not keep the caches from being
                // saved, nor others from compiling.
                wait_until("the worker waits", || !prewarm.has_active_workers());
                assert!(prewarm.state.lock().workers > 0, "still there");
                assert!(!prewarm.has_eager_work());

                // Neither do programs start that are queued by then.
                prewarm.enqueue(dummy_job(MISSING + 1));
                prewarm.changed.notify_all();
                wait_until("all workers wait", || {
                    !prewarm.has_active_workers() && {
                        let state = prewarm.state.lock();
                        state.to_look_up.is_empty() && state.compiling.is_empty()
                    }
                });
                let changed = if is_small_cpu {
                    &mut others
                } else {
                    &mut first
                };
                changed.retain(|&program_id| program_id != MISSING);
                changed.push(MISSING + 1);
                assert_eq!(queued(&prewarm.state.lock()), first, "too little RAM");
                assert_eq!(leftover(&prewarm.state.lock()), others, "too little RAM");
                has_memory.store(true, Ordering::Relaxed);
                prewarm.changed.notify_all();
            }
            wait_until("all are compiled", || prewarm.state.lock().workers == 0);
            assert!(!prewarm.state.lock().has_queued());
            assert!(!prewarm.has_active_workers());
            assert_eq!(prewarm.sleeping_workers.load(Ordering::Relaxed), 0);
        }
    }

    #[test]
    fn programs_queued_after_startup_do_not_bypass_the_eager_budget() {
        for (max_live_programs, eager) in [(0, 128), (96, 128), (256, 256)] {
            let foreground = Arc::new(ForegroundCompiles::default());
            // Nothing is taken out of the queues meanwhile.
            foreground.begin();
            let gate = Arc::new(CompileGate::with_memory(true, || true));
            let prewarm = fake_prewarmer(0x6f09, &foreground, max_live_programs, Some(gate));
            for program_id in 1..=100 {
                assert!(prewarm.state.lock().push(dummy_job(program_id)));
            }
            prewarm.finish_startup_lookup();
            let remaining = prewarm.state.lock().eager_budget_remaining;
            assert_eq!(remaining as u64, eager - 100);

            // The loader queues the rest only now.
            for program_id in 101..=eager + 20 {
                prewarm.enqueue(dummy_job(program_id));
            }
            let first: Vec<_> = (1..=eager).collect();
            assert_eq!(queued(&prewarm.state.lock()), first);
            let mut others: Vec<_> = (eager + 1..=eager + 20).collect();
            assert_eq!(leftover(&prewarm.state.lock()), others);
            assert_eq!(prewarm.state.lock().eager_budget_remaining, 0);

            // They stay in first-use order, and none is queued twice.
            for program_id in [eager + 40, eager + 30, eager + 40, 1] {
                prewarm.enqueue(dummy_job(program_id));
            }
            others.extend([eager + 30, eager + 40]);
            assert_eq!(leftover(&prewarm.state.lock()), others);
            assert_eq!(queued(&prewarm.state.lock()), first);
            assert!(prewarm.stop(Duration::from_secs(20)));
            foreground.end();
        }
    }

    #[test]
    fn only_missing_programs_use_up_the_eager_budget() {
        let prewarm = fake_prewarmer(0x6f0e, &Arc::default(), 0, None);
        let mut state = prewarm.state.lock();
        state.limit_eager_jobs(2);
        let enqueue = |state: &mut GraphicsPrewarmState, program_id| {
            let job = dummy_job(program_id);
            state.to_look_up.push_back(job.dedup_key());
            assert!(state.push(job));
        };
        let missing = || (None, None, Vec::new());
        for program_id in 1..=3 {
            enqueue(&mut state, program_id);
        }
        assert_eq!((queued(&state), leftover(&state)), (vec![1, 2], vec![3]));

        let (first, is_eager) = state.next_look_up().expect("program 1");
        assert!(first.program_id == 1 && is_eager);
        assert!(!prewarm.finish_look_up(&mut state, &first, missing(), is_eager));
        assert_eq!(queued(&state), [1, 2], "missing");

        // Nothing takes the place of a program while it is looked up.
        let (second, is_eager) = state.next_look_up().expect("program 2");
        assert!(second.program_id == 2 && is_eager);
        enqueue(&mut state, 4);
        assert_eq!((queued(&state), leftover(&state)), (vec![1], vec![3, 4]));
        let found = (Some(fake_pipe(4)), Some(fake_pipe(5)), Vec::new());
        assert!(prewarm.finish_look_up(&mut state, &second, found, is_eager));
        assert_eq!(state.eager_budget_remaining, 1);

        for _ in 0..2 {
            let (job, is_eager) = state.next_look_up().expect("programs 3 and 4");
            assert!(!is_eager);
            assert!(!prewarm.finish_look_up(&mut state, &job, missing(), is_eager));
        }
        assert_eq!((queued(&state), leftover(&state)), (vec![1, 3], vec![4]));

        // A draw got to the last one before it could be looked up.
        enqueue(&mut state, 5);
        assert!(state.begin(dummy_job(5).dedup_key()));
        assert!(state.next_look_up().is_none());
        drop(state);
        assert_eq!(prewarm.file.compiled(), 0);
    }

    #[test]
    fn large_cpus_have_no_eager_budget() {
        let large_cpu = Arc::new(CompileGate::with_memory(false, || true));
        for gate in [Some(large_cpu), None] {
            let foreground = Arc::new(ForegroundCompiles::default());
            foreground.begin();
            let prewarm = fake_prewarmer(0x6f0a, &foreground, 0, gate);
            prewarm.finish_startup_lookup();
            for program_id in 1..=600 {
                prewarm.enqueue(dummy_job(program_id));
            }
            let all: Vec<_> = (1..=600).collect();
            assert_eq!(queued(&prewarm.state.lock()), all);
            assert_eq!(leftover(&prewarm.state.lock()), [] as [u64; 0]);
            assert!(prewarm.stop(Duration::from_secs(20)));
            foreground.end();
        }
    }

    #[test]
    fn slow_drivers_compile_few_programs_at_once_and_one_at_a_time() {
        let gate = Arc::new(CompileGate::for_slow_compiler());
        let eager = if gate.is_small_cpu() {
            small_cpu_eager_programs(0) as u64
        } else {
            SLOW_COMPILER_EAGER_PROGRAMS as u64
        };
        assert!(gate.is_small_cpu() || eager <= 64);
        let foreground = Arc::new(ForegroundCompiles::default());
        // Nothing is taken out of the queues meanwhile.
        foreground.begin();
        let prewarm = fake_prewarmer(0x6f0b, &foreground, 0, Some(gate));
        for program_id in 1..=eager + 10 {
            assert!(prewarm.state.lock().push(dummy_job(program_id)));
        }
        prewarm.finish_startup_lookup();
        // The loader queues the rest only now.
        for program_id in eager + 11..=eager + 20 {
            prewarm.enqueue(dummy_job(program_id));
        }
        let first: Vec<_> = (1..=eager).collect();
        assert_eq!(queued(&prewarm.state.lock()), first);
        let others: Vec<_> = (eager + 1..=eager + 20).collect();
        assert_eq!(leftover(&prewarm.state.lock()), others);
        assert_eq!(
            prewarm.state.lock().workers,
            1,
            "no matter how many threads"
        );
        assert!(prewarm.stop(Duration::from_secs(20)));
        foreground.end();
    }

    #[test]
    fn slow_drivers_never_compile_next_to_another_worker() {
        let gate = Arc::new(CompileGate::for_slow_compiler());
        let prewarm = fake_prewarmer(0x6f0c, &Arc::default(), 0, Some(Arc::clone(&gate)));
        let turn = gate.lock();
        for program_id in 1..=3 {
            prewarm.enqueue(dummy_job(program_id));
        }
        std::thread::sleep(Duration::from_millis(60));
        assert_eq!(prewarm.state.lock().queue.len(), 3, "nothing started");
        assert!(prewarm.stop(Duration::from_secs(20)));
        drop(turn);
    }

    #[test]
    fn leftover_programs_do_not_delay_teardown() {
        let gate = Arc::new(CompileGate::with_memory(true, || false));
        let prewarm = fake_prewarmer(0x6f08, &Arc::default(), 0, Some(gate));
        prewarm.state.lock().leftover.push_back(dummy_job(1));
        prewarm.finish_startup_lookup();
        wait_until("the worker waits for RAM", || !prewarm.has_active_workers());
        assert_eq!(prewarm.state.lock().workers, 1);
        assert_eq!(leftover(&prewarm.state.lock()), [1]);
        assert_eq!(prewarm.evict(1), [] as [vk::Pipeline; 0]);
        assert!(!prewarm.state.lock().has_queued(), "deleted");
        let started = Instant::now();
        assert!(prewarm.stop(Duration::from_secs(20)));
        assert!(started.elapsed() < Duration::from_secs(5));
        assert_eq!(prewarm.state.lock().workers, 0);
        assert_eq!(prewarm.sleeping_workers.load(Ordering::Relaxed), 0);
    }

    fn wait_until(what: &str, mut done: impl FnMut() -> bool) {
        let deadline = Instant::now() + Duration::from_secs(30);
        while !done() {
            assert!(Instant::now() < deadline, "{what}");
            std::thread::sleep(Duration::from_millis(5));
        }
    }

    /// A prewarmer without a GPU. Its device can only destroy pipelines, which is enough
    /// for [`dummy_job`]s because they fail for lack of shader stages.
    fn fake_prewarmer(
        device_id: u64,
        foreground: &Arc<ForegroundCompiles>,
        max_live_programs: usize,
        bg_compile_gate: Option<Arc<CompileGate>>,
    ) -> Arc<GraphicsGplPrewarmer> {
        let device = fake_device::new(device_id);
        let cache = vk::PipelineCache::null();
        let file = Arc::new(DriverPipelineCache::with_single(device.clone(), cache));
        Arc::new(GraphicsGplPrewarmer::new(
            device,
            file,
            Arc::clone(foreground),
            DynamicStateCaps::default(),
            false,
            true,
            max_live_programs,
            bg_compile_gate,
        ))
    }

    /// Record libraries `2 * program_id` and `2 * program_id + 1` as just compiled.
    fn finish_fake(prewarm: &GraphicsGplPrewarmer, program_id: u64) {
        let job = dummy_job(program_id);
        assert!(prewarm.state.lock().begin(job.dedup_key()));
        prewarm.finish(
            &mut prewarm.state.lock(),
            job.dedup_key(),
            job.pre_rast_key(prewarm.caps),
            Some(fake_pipe(program_id * 2)),
            job.frag_shader_key(),
            Some(fake_pipe(program_id * 2 + 1)),
        );
    }

    #[test]
    fn a_cap_of_zero_destroys_libraries_at_once_without_recompiling() {
        const DEVICE: u64 = 0x6f01;
        let prewarm = fake_prewarmer(DEVICE, &Arc::default(), 0, None);
        finish_fake(&prewarm, 1);
        assert_eq!(fake_device::destroyed(DEVICE), [2, 3]);

        let job = dummy_job(1);
        let pre_key = job.pre_rast_key(prewarm.caps);
        let fs_key = job.frag_shader_key().expect("fragment stage");
        assert!(prewarm.claim_pre_rast(&pre_key).is_none());
        assert!(prewarm.claim_frag_shader(&fs_key).is_none());
        assert!(!prewarm.has_live_handles());
        assert!(prewarm.state.lock().compiled.contains(&job.dedup_key()));
        assert!(!prewarm.state.lock().begin(job.dedup_key()), "compiled");
        assert!(!prewarm.state.lock().push(dummy_job(1)), "compiled");
        assert_eq!(prewarm.trim_live_handles(), 0);

        // A deleted program is forgotten, so its id may be compiled again.
        assert_eq!(prewarm.evict(1), [] as [vk::Pipeline; 0]);
        assert!(prewarm.state.lock().push(dummy_job(1)));
    }

    #[test]
    fn trimming_destroys_unclaimed_libraries_but_keeps_them_compiled() {
        const DEVICE: u64 = 0x6f02;
        let prewarm = fake_prewarmer(DEVICE, &Arc::default(), 8, None);
        for program_id in 1..=3 {
            finish_fake(&prewarm, program_id);
        }
        let claimed = dummy_job(1).pre_rast_key(prewarm.caps);
        assert_eq!(prewarm.claim_pre_rast(&claimed), Some(fake_pipe(2)));
        assert_eq!(fake_device::destroyed(DEVICE), [] as [u64; 0]);

        assert_eq!(prewarm.trim_live_handles(), 5);
        assert_eq!(
            fake_device::destroyed(DEVICE),
            [3, 4, 5, 6, 7],
            "all but the claimed one"
        );
        assert_eq!(prewarm.trim_live_handles(), 0);
        for program_id in 1..=3 {
            let job = dummy_job(program_id);
            assert!(!prewarm.state.lock().push(job), "still compiled");
        }

        // There is room for new libraries again.
        finish_fake(&prewarm, 4);
        assert_eq!(fake_device::destroyed(DEVICE).len(), 5);
        assert_eq!(prewarm.trim_live_handles(), 2);
    }

    #[test]
    fn nothing_is_destroyed_while_a_library_is_created() {
        const DEVICE: u64 = 0x6f10;
        let prewarm = fake_prewarmer(DEVICE, &Arc::default(), 8, None);
        for program_id in 1..=2 {
            finish_fake(&prewarm, program_id);
        }
        // The render thread does not wait for that either.
        let creating = prewarm.file.pipeline_create_guard();
        assert_eq!(prewarm.trim_live_handles(), 4);
        assert!(!prewarm.has_live_handles());
        assert_eq!(prewarm.trim_live_handles(), 0, "counted once");
        assert_eq!(fake_device::destroyed(DEVICE), [] as [u64; 0]);
        drop(creating);

        // Whoever finishes next makes up for it, even if everything of its own is kept.
        finish_fake(&prewarm, 3);
        assert_eq!(fake_device::destroyed(DEVICE), [2, 3, 4, 5]);

        let creating = prewarm.file.pipeline_create_guard();
        prewarm.cancel();
        assert_eq!(fake_device::destroyed(DEVICE), [2, 3, 4, 5]);
        drop(creating);
        assert!(prewarm.stop(Duration::from_secs(5)));
        assert_eq!(fake_device::destroyed(DEVICE), [2, 3, 4, 5, 6, 7]);
    }

    #[test]
    fn the_startup_lookup_destroys_in_batches() {
        const DEVICE: u64 = 0x6f11;
        const BATCH: u64 = PENDING_DESTROY_BATCH as u64;
        let prewarm = fake_prewarmer(DEVICE, &Arc::default(), 8, None);
        prewarm.file.begin_startup_lookup();
        // The driver cache only has one library of each program.
        let look_up = |program_id: u64| {
            let job = dummy_job(program_id);
            let mut state = prewarm.state.lock();
            assert!(state.begin(job.dedup_key()));
            let half = (None, None, vec![fake_pipe(program_id)]);
            assert!(!prewarm.finish_look_up(&mut state, &job, half, false));
            drop(state);
        };
        for program_id in 1..BATCH {
            look_up(program_id);
        }
        assert_eq!(fake_device::destroyed(DEVICE), [] as [u64; 0]);
        look_up(BATCH);
        let batch: Vec<_> = (1..=BATCH).collect();
        assert_eq!(fake_device::destroyed(DEVICE), batch);

        // The rest does not outlive the lookup.
        look_up(BATCH + 1);
        assert_eq!(fake_device::destroyed(DEVICE), batch);
        assert!(prewarm.file.finish_startup_lookup());
        prewarm.finish_startup_lookup();
        let all: Vec<_> = (1..=BATCH + 1).collect();
        assert_eq!(fake_device::destroyed(DEVICE), all);
        assert!(prewarm.stop(Duration::from_secs(20)));
    }

    #[test]
    fn workers_leave_jobs_queued_until_it_is_their_turn() {
        let gate = Arc::new(CompileGate::with_room(|| false));
        let prewarm = fake_prewarmer(0x6f03, &Arc::default(), 8, Some(Arc::clone(&gate)));
        let turn = gate.lock();
        for program_id in 1..=3 {
            prewarm.enqueue(dummy_job(program_id));
        }
        std::thread::sleep(Duration::from_millis(60));
        assert_eq!(prewarm.state.lock().queue.len(), 3, "nothing started");
        assert!(prewarm.state.lock().compiling.is_empty());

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
        prewarm.enqueue(dummy_job(4));
        assert!(prewarm.stop(Duration::from_secs(5)));
        drop(turn);
    }

    #[test]
    fn two_workers_need_little_free_vram_no_matter_what_has_spilled() {
        let gate = Arc::new(CompileGate::with_room(|| true));
        let prewarm = fake_prewarmer(0x6f0f, &Arc::default(), 8, Some(Arc::clone(&gate)));
        // The compute prewarmer has the first turn.
        let turn = gate.lock();
        prewarm.file.vram().report_usage(3111, 3299, 0);
        for program_id in 1..=3 {
            prewarm.enqueue(dummy_job(program_id));
        }
        std::thread::sleep(Duration::from_millis(60));
        assert_eq!(
            prewarm.state.lock().queue.len(),
            3,
            "188 MiB are too little"
        );

        prewarm.file.vram().report_usage(3099, 3299, 512);
        wait_until("all are compiled", || prewarm.state.lock().workers == 0);
        assert!(prewarm.state.lock().queue.is_empty());
        drop(turn);
    }

    #[test]
    fn nothing_is_kept_alive_while_vram_is_tight() {
        const DEVICE: u64 = 0x6f06;
        let prewarm = fake_prewarmer(DEVICE, &Arc::default(), 8, None);
        prewarm.file.vram().report_usage(3111, 3299, 0);
        finish_fake(&prewarm, 1);
        assert_eq!(fake_device::destroyed(DEVICE), [2, 3]);
        assert!(!prewarm.state.lock().push(dummy_job(1)), "still compiled");

        prewarm.file.vram().report_usage(2000, 3299, 0);
        finish_fake(&prewarm, 2);
        finish_fake(&prewarm, 3);
        assert_eq!(fake_device::destroyed(DEVICE), [2, 3]);
        assert!(prewarm.has_live_handles());

        // Spilled textures alone do not discard live GPL handles while free VRAM remains ample
        // (live count stays bounded by `max_live_programs`).
        prewarm.file.vram().report_usage(2000, 3299, 512);
        finish_fake(&prewarm, 4);
        assert_eq!(fake_device::destroyed(DEVICE), [2, 3]);
        assert!(prewarm.has_live_handles());

        // What was kept until then goes together with the next one once free VRAM gets low.
        prewarm.file.vram().report_usage(3111, 3299, 0);
        finish_fake(&prewarm, 5);
        assert_eq!(
            fake_device::destroyed(DEVICE),
            [2, 3, 4, 5, 6, 7, 8, 9, 10, 11]
        );
        assert!(!prewarm.has_live_handles());
        assert_eq!(prewarm.trim_live_handles(), 0);
    }

    #[test]
    fn unclaimed_libraries_are_counted_without_a_lock() {
        let prewarm = fake_prewarmer(0x6f0d, &Arc::default(), 2, None);
        let live = || prewarm.live_handles.load(Ordering::Relaxed);
        let job = dummy_job(1);
        let pre_key = job.pre_rast_key(prewarm.caps);
        let fs_key = job.frag_shader_key().expect("fragment stage");
        assert!(!prewarm.has_live_handles());
        finish_fake(&prewarm, 1);
        assert_eq!(live(), 2);
        assert!(prewarm.claim_pre_rast(&pre_key).is_some());
        assert_eq!(live(), 1);
        assert!(prewarm.claim_pre_rast(&pre_key).is_none());
        assert_eq!(live(), 1);
        assert!(prewarm.claim_frag_shader(&fs_key).is_some());
        assert!(!prewarm.has_live_handles());

        for program_id in 2..=4 {
            finish_fake(&prewarm, program_id);
        }
        assert_eq!(live(), 4, "at the cap");
        assert_eq!(prewarm.evict(4).len(), 2);
        assert_eq!(live(), 2);
        assert_eq!(prewarm.trim_live_handles(), 2);
        assert!(!prewarm.has_live_handles());
        finish_fake(&prewarm, 5);
        assert!(prewarm.has_live_handles());
        prewarm.cancel();
        assert!(!prewarm.has_live_handles());
    }

    /// A device whose driver has a cache and compiles at once, for tests without a GPU.
    mod compiling_device {
        use ash::vk::{self, Handle as _};
        use parking_lot::Mutex;

        /// Pipelines compiled so far. They are named after what they consist of.
        static COMPILED: Mutex<Vec<u64>> = Mutex::new(Vec::new());

        /// The library of `layout` that has `stage`. Each program of a test needs a layout
        /// of its own.
        pub fn library(layout: u64, stage: vk::ShaderStageFlags) -> vk::Pipeline {
            vk::Pipeline::from_raw(layout << 8 | u64::from(stage.as_raw()))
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

        unsafe extern "system" fn create_graphics_pipelines(
            _device: vk::Device,
            _cache: vk::PipelineCache,
            count: u32,
            infos: *const vk::GraphicsPipelineCreateInfo<'_>,
            _allocator: *const vk::AllocationCallbacks<'_>,
            pipelines: *mut vk::Pipeline,
        ) -> vk::Result {
            assert_eq!(count, 1);
            // SAFETY: there is one valid create info, with at least one stage.
            let (info, stage) = unsafe { (&*infos, (*(*infos).p_stages).stage) };
            let library = library(info.layout.as_raw(), stage);
            let mut compiled = COMPILED.lock();
            let look_up = vk::PipelineCreateFlags::FAIL_ON_PIPELINE_COMPILE_REQUIRED;
            if !compiled.contains(&library.as_raw()) {
                if info.flags.contains(look_up) {
                    return vk::Result::PIPELINE_COMPILE_REQUIRED;
                }
                compiled.push(library.as_raw());
            }
            drop(compiled);
            // SAFETY: the caller wants the only pipeline there.
            unsafe { pipelines.write(library) };
            vk::Result::SUCCESS
        }

        unsafe extern "system" fn destroy_pipeline(
            _device: vk::Device,
            _pipeline: vk::Pipeline,
            _allocator: *const vk::AllocationCallbacks<'_>,
        ) {
        }

        pub fn new() -> ash::Device {
            // SAFETY: each function has the signature of what it stands for, and no other
            // function of the device is ever called.
            unsafe {
                ash::Device::load_with(
                    |name| match name.to_bytes() {
                        b"vkCreateShaderModule" => create_shader_module as *const _,
                        b"vkDestroyShaderModule" => destroy_shader_module as *const _,
                        b"vkCreateGraphicsPipelines" => create_graphics_pipelines as *const _,
                        b"vkDestroyPipeline" => destroy_pipeline as *const _,
                        _ => std::ptr::null(),
                    },
                    vk::Device::from_raw(1),
                )
            }
        }
    }

    #[test]
    fn libraries_are_never_created_and_destroyed_at_once() {
        const THREADS: u64 = 4;
        const JOBS: u64 = 120;
        let (device, driver) = touchy_device::new();
        let prewarm = prewarmer_on(device, None);
        prewarm.file.begin_startup_lookup();
        std::thread::scope(|scope| {
            for thread in 0..THREADS {
                let prewarm = &prewarm;
                scope.spawn(move || {
                    for job in 0..JOBS {
                        // The others are still at it, and go on to compile.
                        if thread == 0 && job == JOBS / 2 {
                            assert!(prewarm.file.finish_startup_lookup());
                            prewarm.finish_startup_lookup();
                        }
                        let program_id = 1 + job * THREADS + thread;
                        prewarm.compile_now(&compiling_job(program_id, program_id % 5 != 0));
                        if job % 3 == thread % 3 {
                            prewarm.trim_live_handles();
                        }
                    }
                });
            }
        });
        wait_until("the workers finish", || prewarm.state.lock().workers == 0);
        assert!(!prewarm.state.lock().has_queued());
        assert!(prewarm.stop(Duration::from_secs(30)));
        assert_eq!(prewarm.state.lock().pending_destroy.len(), 0);
        assert_eq!(prewarm.file.pending_pipeline_destroys(), 0);

        let programs = THREADS * JOBS;
        assert_eq!(prewarm.state.lock().compiled.len() as u64, programs);
        assert!(driver.created() > programs);
        assert!(driver.max_active_creates() > 1, "still in parallel");
        assert_eq!(driver.live(), 0, "none leaked");
    }

    #[test]
    fn both_prewarmers_and_the_render_thread_get_along_on_a_touchy_driver() {
        const THREADS: u64 = 3;
        const JOBS: u64 = 80;
        const SHARDS: u64 = 8;
        let (device, driver) = touchy_device::new();
        let caches = (1..=SHARDS + 1).map(vk::PipelineCache::from_raw);
        let file = DriverPipelineCache::serialized(device.clone(), caches.collect());
        let file = Arc::new(file);
        let graphics = prewarmer_with(device.clone(), Arc::clone(&file), None);
        let foreground = Arc::default();
        let compute = ComputePrewarmer::new(device, Arc::clone(&file), foreground, 8, None);
        let compute = Arc::new(compute);

        let add = |program_id: u64| {
            let code = program_id.to_le_bytes().to_vec();
            file.add_program(program_id, &[(ShaderStage::Vertex, code)]);
        };
        // What the recorder does with a pipeline once the GPU is done with it.
        let retire = |pipeline: Option<vk::Pipeline>| {
            file.queue_pipeline_destroy(pipeline);
            file.drain_pending_pipeline_destroys(false);
        };
        std::thread::scope(|scope| {
            for thread in 0..THREADS {
                let (graphics, compute) = (&graphics, &compute);
                scope.spawn(move || {
                    for index in 0..JOBS {
                        let program_id = 1 + index * THREADS + thread;
                        add(program_id);
                        let job = compiling_job(program_id, program_id % 5 != 0);
                        graphics.compile_now(&job);
                        if index % 3 == thread {
                            let (pre, fs) = claim(graphics, &job);
                            retire(pre);
                            retire(fs);
                            graphics.trim_live_handles();
                        }
                    }
                });
                scope.spawn(move || {
                    for index in 0..JOBS {
                        let program_id = 100_001 + index * THREADS + thread;
                        add(program_id);
                        let key = ComputePipelineKey {
                            program_id,
                            pipeline_layout: vk::PipelineLayout::from_raw(program_id),
                        };
                        compute.compile_now(&ComputeJob {
                            key,
                            spirv: crate::program::CompressedSpirv::from_stages(&[(
                                ShaderStage::Compute,
                                vec![0; 20],
                            )]),
                            subgroup_size: None,
                            require_full_subgroups: false,
                        });
                        if index % 3 == thread {
                            retire(compute.claim(key));
                            compute.trim_live_handles();
                        }
                    }
                });
            }
        });
        assert!(graphics.stop(Duration::from_secs(30)));
        assert!(compute.stop(Duration::from_secs(30)));
        assert_eq!(driver.max_active_graphics(), 1, "libraries take turns");
        assert!(driver.max_active_creates() > 2, "compute does not");
        assert!(!driver.has_shared_cache());
        assert!(driver.created() >= THREADS * JOBS * 2);
        assert_eq!(driver.live(), 0, "none leaked");
    }

    /// A prewarmer whose driver is a [`compiling_device`].
    fn compiling_prewarmer(bg_compile_gate: Option<Arc<CompileGate>>) -> Arc<GraphicsGplPrewarmer> {
        prewarmer_on(compiling_device::new(), bg_compile_gate)
    }

    /// A prewarmer for a device without a GPU that can compile.
    fn prewarmer_on(
        device: ash::Device,
        bg_compile_gate: Option<Arc<CompileGate>>,
    ) -> Arc<GraphicsGplPrewarmer> {
        let cache = vk::PipelineCache::null();
        let file = Arc::new(DriverPipelineCache::with_single(device.clone(), cache));
        prewarmer_with(device, file, bg_compile_gate)
    }

    /// [`prewarmer_on`] with an existing `file`.
    fn prewarmer_with(
        device: ash::Device,
        file: Arc<DriverPipelineCache>,
        bg_compile_gate: Option<Arc<CompileGate>>,
    ) -> Arc<GraphicsGplPrewarmer> {
        let caps = DynamicStateCaps::default();
        let foreground = Arc::default();
        Arc::new(GraphicsGplPrewarmer::new(
            device,
            file,
            foreground,
            caps,
            false,
            true,
            8,
            bg_compile_gate,
        ))
    }

    /// A job that a [`compiling_device`] can compile.
    fn compiling_job(program_id: u64, has_fragment: bool) -> GraphicsGplJob {
        let mut spirv = vec![(ShaderStage::Vertex, vec![0; 20])];
        if has_fragment {
            spirv.push((ShaderStage::Fragment, vec![0; 20]));
        }
        GraphicsGplJob {
            pipeline_layout: vk::PipelineLayout::from_raw(program_id),
            spirv: crate::program::CompressedSpirv::from_stages(&spirv),
            has_fragment,
            ..dummy_job(program_id)
        }
    }

    /// Claim all libraries of `job`.
    fn claim(
        prewarm: &GraphicsGplPrewarmer,
        job: &GraphicsGplJob,
    ) -> (Option<vk::Pipeline>, Option<vk::Pipeline>) {
        let pre = prewarm.claim_pre_rast(&job.pre_rast_key(prewarm.caps));
        let fs_key = job.frag_shader_key();
        (pre, fs_key.and_then(|key| prewarm.claim_frag_shader(&key)))
    }

    #[test]
    fn workers_find_late_programs_in_the_driver_cache_even_while_ram_is_short() {
        use compiling_device::library;
        const VERTEX: vk::ShaderStageFlags = vk::ShaderStageFlags::VERTEX;
        const FRAGMENT: vk::ShaderStageFlags = vk::ShaderStageFlags::FRAGMENT;

        let jobs: Vec<_> = (11..=14).map(|id| compiling_job(id, true)).collect();
        let prewarm = compiling_prewarmer(None);
        for job in [&jobs[1], &jobs[3]] {
            prewarm.compile_now(job);
        }

        // In the next session, the game is already running when they are queued.
        let has_memory = Arc::new(AtomicBool::new(false));
        let gate = {
            let has_memory = Arc::clone(&has_memory);
            CompileGate::with_memory(true, move || has_memory.load(Ordering::Relaxed))
        };
        let prewarm = compiling_prewarmer(Some(Arc::new(gate)));
        prewarm.file.begin_startup_lookup();
        assert!(prewarm.file.finish_startup_lookup());
        prewarm.finish_startup_lookup();
        for job in jobs.iter().rev() {
            prewarm.enqueue(job.clone());
            // The last worker is still there, waiting for RAM.
            wait_until("it is looked up", || {
                prewarm.state.lock().to_look_up.is_empty() && !prewarm.has_active_workers()
            });
        }
        assert_eq!(queued(&prewarm.state.lock()), [11, 13]);
        assert_eq!(prewarm.file.compiled(), 0, "too little RAM");
        let libraries = |id| (Some(library(id, VERTEX)), Some(library(id, FRAGMENT)));
        assert_eq!(claim(&prewarm, &jobs[1]), libraries(12));
        assert_eq!(claim(&prewarm, &jobs[3]), libraries(14));

        has_memory.store(true, Ordering::Relaxed);
        prewarm.changed.notify_all();
        wait_until("the others are compiled", || {
            prewarm.state.lock().workers == 0
        });
        assert_eq!(prewarm.file.compiled(), 4);
        assert_eq!(claim(&prewarm, &jobs[0]), libraries(11));
        assert_eq!(claim(&prewarm, &jobs[2]), libraries(13));
    }

    #[test]
    fn depth_only_programs_are_compiled_looked_up_and_claimed() {
        use compiling_device::library;
        const VERTEX: vk::ShaderStageFlags = vk::ShaderStageFlags::VERTEX;
        const FRAGMENT: vk::ShaderStageFlags = vk::ShaderStageFlags::FRAGMENT;

        let depth_only = compiling_job(1, false);
        let with_fragment = compiling_job(2, true);
        let missing = compiling_job(3, false);

        let prewarm = compiling_prewarmer(None);
        prewarm.compile_now(&depth_only);
        assert_eq!(prewarm.file.compiled(), 1, "a single library");
        prewarm.compile_now(&depth_only);
        assert_eq!(prewarm.file.compiled(), 1, "compiled once");
        prewarm.enqueue(with_fragment.clone());
        wait_until("the worker finishes", || !prewarm.has_active_workers());
        assert_eq!(prewarm.file.compiled(), 3);
        // A draw has a fragment key even without a fragment stage.
        let mut no_fragment = with_fragment.frag_shader_key().expect("fragment stage");
        no_fragment.has_fragment = false;
        assert!(prewarm.claim_frag_shader(&no_fragment).is_none());
        let expected = (Some(library(1, VERTEX)), None);
        assert_eq!(claim(&prewarm, &depth_only), expected);
        assert_eq!(claim(&prewarm, &depth_only), (None, None), "claimed once");
        let expected = (Some(library(2, VERTEX)), Some(library(2, FRAGMENT)));
        assert_eq!(claim(&prewarm, &with_fragment), expected);

        // The next start finds both of them in the cache of the driver.
        let prewarm = compiling_prewarmer(None);
        prewarm.file.begin_startup_lookup();
        for job in [&depth_only, &with_fragment, &missing] {
            prewarm.compile_now(job);
        }
        assert_eq!(prewarm.state.lock().found_at_startup, 2);
        assert_eq!(queued(&prewarm.state.lock()), [3]);
        assert_eq!(prewarm.file.compiled(), 0, "nothing new");
        let expected = (Some(library(1, VERTEX)), None);
        assert_eq!(claim(&prewarm, &depth_only), expected);
        let expected = (Some(library(2, VERTEX)), Some(library(2, FRAGMENT)));
        assert_eq!(claim(&prewarm, &with_fragment), expected);

        assert!(prewarm.file.finish_startup_lookup());
        prewarm.finish_startup_lookup();
        wait_until("the worker finishes", || !prewarm.has_active_workers());
        assert_eq!(prewarm.file.compiled(), 1);
        let expected = (Some(library(3, VERTEX)), None);
        assert_eq!(claim(&prewarm, &missing), expected);
    }

    #[test]
    fn workers_pause_after_an_allocation_did_not_fit() {
        let prewarm = fake_prewarmer(0x6f07, &Arc::default(), 8, None);
        // Little free VRAM alone does not stop them.
        prewarm.file.vram().report_usage(3111, 3299, 0);
        prewarm.enqueue(dummy_job(1));
        let deadline = Instant::now() + Duration::from_secs(30);
        while prewarm.has_active_workers() {
            assert!(Instant::now() < deadline, "the worker finishes");
            std::thread::sleep(Duration::from_millis(5));
        }

        prewarm.file.vram().report_exhausted(Instant::now());
        prewarm.enqueue(dummy_job(2));
        std::thread::sleep(Duration::from_millis(60));
        assert!(prewarm.has_active_workers());
        assert_eq!(prewarm.state.lock().queue.len(), 1, "nothing started");
        // Teardown does not wait for the pause to end.
        let started = Instant::now();
        assert!(prewarm.stop(Duration::from_secs(20)));
        assert!(started.elapsed() < Duration::from_secs(5));
    }

    #[test]
    fn background_workers_yield_to_foreground_and_stop_cleanly() {
        let foreground = Arc::new(ForegroundCompiles::default());
        let prewarm = fake_prewarmer(0x6f04, &foreground, MAX_PREWARMED_LIVE_PROGRAMS, None);
        foreground.begin();
        prewarm.enqueue(dummy_job(1));
        prewarm.enqueue(dummy_job(2));
        std::thread::sleep(Duration::from_millis(60));
        assert!(prewarm.has_active_workers());
        assert_eq!(prewarm.state.lock().queue.len(), 2);
        assert!(prewarm.stop(Duration::from_secs(2)));
        assert!(!prewarm.has_active_workers());
        foreground.end();
    }

    /// A prewarmer like the one of `device`, but with a live handle cap of its own.
    fn real_prewarmer(
        device: &VulkanDevice,
        max_live_programs: usize,
    ) -> Arc<GraphicsGplPrewarmer> {
        let own = device.graphics_prewarm();
        Arc::new(GraphicsGplPrewarmer::new(
            own.device.clone(),
            Arc::clone(&own.file),
            Arc::clone(&own.foreground),
            own.caps,
            own.fill_non_solid,
            own.enabled,
            max_live_programs,
            None,
        ))
    }

    #[test]
    #[allow(clippy::cast_possible_truncation)]
    fn startup_only_looks_up_what_the_driver_cache_has() {
        let Ok(device) = VulkanDevice::new() else {
            return;
        };
        if !device.graphics_prewarm().is_enabled()
            || !device.pipeline_creation_cache_control_supported()
        {
            return;
        }
        let layout_entry = device
            .layout_cache()
            .get_or_create(
                device.device(),
                PipelineLayoutKey { sets: vec![vec![]] },
                false,
                false,
                false,
                0,
                NonUabDescriptorLimits::CONSERVATIVE,
            )
            .expect("empty layout");
        // The driver may know shaders from earlier runs, so output a new color.
        let nonce = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map_or(1, |time| time.as_nanos() as u32);
        let job = |program_id: u64| {
            let bytes = |words: &[u32]| words.iter().flat_map(|w| w.to_le_bytes()).collect();
            let mut fragment = crate::shaders::TRIANGLE_FRAG_SPV.to_vec();
            // `OpConstant %float 0`
            let zero = fragment
                .windows(4)
                .position(|words| words == [0x0004_002b, 6, 9, 0])
                .expect("constant");
            let color = nonce.wrapping_add(program_id as u32) & 0x7f_ffff;
            fragment[zero + 3] = 0.5f32.to_bits() | color;
            GraphicsGplJob {
                program_id,
                pipeline_layout: layout_entry.pipeline_layout,
                spirv: crate::program::CompressedSpirv::from_stages(&[
                    (
                        ShaderStage::Vertex,
                        bytes(crate::shaders::TRIANGLE_VERT_SPV),
                    ),
                    (ShaderStage::Fragment, bytes(&fragment)),
                ]),
                samples: vk::SampleCountFlags::TYPE_1,
                has_tcs_tes: false,
                has_fragment: true,
                negative_one_to_one: true,
            }
        };
        let jobs: Vec<_> = (9101..=9103).map(job).collect();
        real_prewarmer(&device, 0).compile_now(&jobs[1]);

        let own = device.graphics_prewarm();
        // Programs that nobody has added all share a cache.
        let file = Arc::new(DriverPipelineCache::with_single(
            own.device.clone(),
            own.file.lease(jobs[1].program_id).cache(),
        ));
        let prewarm = Arc::new(GraphicsGplPrewarmer::new(
            own.device.clone(),
            file,
            Arc::default(),
            own.caps,
            own.fill_non_solid,
            own.enabled,
            8,
            None,
        ));
        prewarm.file.begin_startup_lookup();
        for job in jobs.iter().rev() {
            prewarm.compile_now(job);
        }
        {
            let state = prewarm.state.lock();
            assert_eq!(queued(&state), [9101, 9103]);
            assert_eq!(state.found_at_startup, 1);
            assert!(state.compiled.contains(&jobs[1].dedup_key()));
            assert_eq!(state.workers, 0);
        }
        assert_eq!(prewarm.file.compiled(), 0, "nothing new");

        assert!(prewarm.file.finish_startup_lookup());
        prewarm.finish_startup_lookup();
        let deadline = Instant::now() + Duration::from_secs(30);
        while prewarm.has_active_workers() {
            assert!(Instant::now() < deadline, "workers finish");
            std::thread::sleep(Duration::from_millis(5));
        }
        for job in &jobs {
            let pre = prewarm.claim_pre_rast(&job.pre_rast_key(own.caps));
            let fs_key = job.frag_shader_key().expect("fragment stage");
            let fs = prewarm.claim_frag_shader(&fs_key);
            for library in [pre, fs] {
                let library = library.expect("compiled or found");
                // SAFETY: never bound to any command buffer.
                unsafe { device.device().destroy_pipeline(library, None) };
            }
        }
        assert!(prewarm.stop(Duration::from_secs(30)));
    }

    #[test]
    fn real_vulkan_prewarmer_compiles_claims_once_and_evicts() {
        let Ok(device) = VulkanDevice::new() else {
            return;
        };
        if !device.dynamic_rendering_supported() || !device.graphics_pipeline_library_supported() {
            return;
        }
        let layout_entry = device
            .layout_cache()
            .get_or_create(
                device.device(),
                PipelineLayoutKey { sets: vec![vec![]] },
                false,
                false,
                false,
                0,
                NonUabDescriptorLimits::CONSERVATIVE,
            )
            .expect("empty layout");
        let spirv_bytes =
            |words: &[u32]| -> Vec<u8> { words.iter().flat_map(|w| w.to_le_bytes()).collect() };
        let spirv_stages = vec![
            (
                ShaderStage::Vertex,
                spirv_bytes(crate::shaders::TRIANGLE_VERT_SPV),
            ),
            (
                ShaderStage::Fragment,
                spirv_bytes(crate::shaders::TRIANGLE_FRAG_SPV),
            ),
        ];
        let spirv = crate::program::CompressedSpirv::from_stages(&spirv_stages);
        let caps = device.dynamic_state_caps();
        // The device's own prewarmer keeps no libraries while its VRAM cap is 0.
        let prewarm = real_prewarmer(&device, 8);

        // 1. Synchronous compile_now + O(1) claim_pre_rast / claim_frag_shader.
        let job1 = GraphicsGplJob {
            program_id: 9001,
            pipeline_layout: layout_entry.pipeline_layout,
            spirv: spirv.clone(),
            samples: vk::SampleCountFlags::TYPE_1,
            has_tcs_tes: false,
            has_fragment: true,
            negative_one_to_one: true,
        };
        let pre_key1 = job1.pre_rast_key(caps);
        let fs_key1 = job1.frag_shader_key().expect("fragment stage");
        prewarm.compile_now(&job1);
        // Second compile_now is a no-op (already compiled once).
        prewarm.compile_now(&job1);

        let pre_lib = prewarm
            .claim_pre_rast(&pre_key1)
            .expect("claimed formatless pre-rast library");
        let fs_lib = prewarm
            .claim_frag_shader(&fs_key1)
            .expect("claimed formatless frag-shader library");
        assert_ne!(pre_lib, vk::Pipeline::null());
        assert_ne!(fs_lib, vk::Pipeline::null());
        // Claiming a second time returns None (moved out on first claim).
        assert!(prewarm.claim_pre_rast(&pre_key1).is_none());
        assert!(prewarm.claim_frag_shader(&fs_key1).is_none());
        // SAFETY: never bound to any command buffer.
        unsafe {
            device.device().destroy_pipeline(pre_lib, None);
            device.device().destroy_pipeline(fs_lib, None);
        }

        // 2. Background enqueue + wait + evict destroys both unused libraries cleanly.
        let job2 = GraphicsGplJob {
            program_id: 9002,
            pipeline_layout: layout_entry.pipeline_layout,
            spirv,
            samples: vk::SampleCountFlags::TYPE_1,
            has_tcs_tes: false,
            has_fragment: true,
            negative_one_to_one: true,
        };
        let pre_key2 = job2.pre_rast_key(caps);
        prewarm.enqueue(job2);
        let deadline = Instant::now() + Duration::from_secs(5);
        while prewarm.has_active_workers() && Instant::now() < deadline {
            std::thread::sleep(Duration::from_millis(5));
        }
        let evicted = prewarm.evict(9002);
        assert_eq!(
            evicted.len(),
            2,
            "evict must return both pre-rast and fs libs"
        );
        assert!(prewarm.claim_pre_rast(&pre_key2).is_none());
        for pipe in evicted {
            // SAFETY: never bound to any command buffer.
            unsafe { device.device().destroy_pipeline(pipe, None) };
        }

        // 3. Without room for live handles, a repeated compile_now does nothing.
        let job3 = GraphicsGplJob {
            program_id: 9003,
            ..job1
        };
        let uncached = real_prewarmer(&device, 0);
        let compiled = uncached.file.compiled();
        uncached.compile_now(&job3);
        assert_eq!(uncached.file.compiled(), compiled + 2);
        uncached.compile_now(&job3);
        assert_eq!(uncached.file.compiled(), compiled + 2, "compiled once");
        let pre_key3 = job3.pre_rast_key(caps);
        let fs_key3 = job3.frag_shader_key().expect("fragment stage");
        assert!(uncached.claim_pre_rast(&pre_key3).is_none());
        assert!(uncached.claim_frag_shader(&fs_key3).is_none());

        // 4. A depth-only program is a single library.
        let job4 = GraphicsGplJob {
            program_id: 9004,
            spirv: crate::program::CompressedSpirv::from_stages(&[spirv_stages[0].clone()]),
            has_fragment: false,
            ..job3
        };
        let compiled = prewarm.file.compiled();
        prewarm.compile_now(&job4);
        assert_eq!(prewarm.file.compiled(), compiled + 1);
        let library = prewarm
            .claim_pre_rast(&job4.pre_rast_key(caps))
            .expect("claimed depth-only library");
        assert_ne!(library, vk::Pipeline::null());
        // SAFETY: never bound to any command buffer.
        unsafe { device.device().destroy_pipeline(library, None) };
        assert!(!prewarm.has_live_handles());
    }

    #[test]
    fn finish_startup_lookup_skips_workers_when_stopped() {
        let prewarm = fake_prewarmer(0x6f06, &Arc::default(), 0, None);
        assert!(prewarm.state.lock().push(dummy_job(1)));
        prewarm.cancel();
        prewarm.finish_startup_lookup();
        assert!(!prewarm.has_active_workers());
    }

    #[test]
    fn has_active_workers_counts_pending_lookups_for_sleeping_workers() {
        let prewarm = fake_prewarmer(0x6f0f, &Arc::default(), 0, None);
        // With no workers spawned, pending lookups alone do not report active workers.
        prewarm.state.lock().to_look_up.push_back((1, 1));
        assert!(!prewarm.has_active_workers());

        // A sleeping worker with a newly queued lookup is considered active until
        // it wakes up and drains `to_look_up`.
        prewarm.state.lock().workers = 1;
        prewarm.sleeping_workers.store(1, Ordering::Relaxed);
        assert!(prewarm.has_active_workers());

        // Once `to_look_up` is drained while the worker is sleeping, it is inactive.
        prewarm.state.lock().to_look_up.clear();
        assert!(!prewarm.has_active_workers());

        // Clean up simulated state so drop invariants stay consistent.
        prewarm.state.lock().workers = 0;
        prewarm.sleeping_workers.store(0, Ordering::Relaxed);
    }

    #[test]
    fn progress_reports_pending_and_compiled_counts() {
        let prewarm = fake_prewarmer(0x6f10, &Arc::default(), 4, None);
        assert_eq!(prewarm.progress(), (0, 0, 0, 0));

        let j1 = dummy_job(1);
        let j2 = dummy_job(2);
        assert!(prewarm.state.lock().push(j1.clone()));
        assert!(prewarm.state.lock().push(j2.clone()));
        assert_eq!(prewarm.progress(), (0, 2, 0, 0));

        let dedup = j1.dedup_key();
        let pre_key = j1.pre_rast_key(prewarm.caps);
        let fs_key = j1.frag_shader_key();
        assert!(prewarm.state.lock().begin(dedup));
        assert_eq!(prewarm.progress(), (0, 2, 0, 0));

        prewarm.finish(
            &mut prewarm.state.lock(),
            dedup,
            pre_key,
            Some(vk::Pipeline::from_raw(10)),
            fs_key,
            Some(vk::Pipeline::from_raw(11)),
        );
        assert_eq!(prewarm.progress(), (1, 1, 0, 0));

        // Partial/failed library build increments `failed` count.
        let dedup2 = j2.dedup_key();
        let pre_key2 = j2.pre_rast_key(prewarm.caps);
        let fs_key2 = j2.frag_shader_key();
        assert!(prewarm.state.lock().begin(dedup2));
        prewarm.finish(
            &mut prewarm.state.lock(),
            dedup2,
            pre_key2,
            Some(vk::Pipeline::from_raw(12)),
            fs_key2,
            None,
        );
        assert_eq!(prewarm.progress(), (1, 0, 0, 1));
    }

    #[test]
    fn reset_for_next_title_clears_stopped_flag_and_allows_subsequent_batch_title() {
        let prewarm = fake_prewarmer(0x6f11, &Arc::default(), 4, None);
        let j1 = dummy_job(1);
        let dedup = j1.dedup_key();
        let pre_key = j1.pre_rast_key(prewarm.caps);
        let fs_key = j1.frag_shader_key();
        assert!(prewarm.state.lock().begin(dedup));
        prewarm.finish(
            &mut prewarm.state.lock(),
            dedup,
            pre_key,
            None,
            fs_key,
            None,
        );
        assert_eq!(prewarm.progress(), (0, 0, 0, 1));

        assert!(prewarm.stop(Duration::from_secs(1)));
        assert!(prewarm.state.lock().stopped);
        assert!(!prewarm.state.lock().push(dummy_job(2)));

        prewarm.reset_for_next_title();
        assert!(!prewarm.state.lock().stopped);
        assert_eq!(prewarm.progress(), (0, 0, 0, 0));
        assert!(prewarm.state.lock().push(dummy_job(2)));
        assert_eq!(prewarm.progress(), (0, 1, 0, 0));
    }
}
