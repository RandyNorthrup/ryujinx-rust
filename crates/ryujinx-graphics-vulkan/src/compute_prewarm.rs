// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! Compute pipelines compiled ahead of their first dispatch.
//!
//! Large compute shaders take the driver seconds each. The ones known from the shader
//! disk cache are compiled in parallel while the game loads. What is left after that goes
//! to a few low-priority workers that pause while the render thread compiles something
//! itself, and a dispatch that gets there first takes over whatever has not been started.

use std::collections::{HashMap, HashSet, VecDeque};
use std::sync::Arc;
use std::time::{Duration, Instant};

use ash::vk;
use parking_lot::{Condvar, Mutex, MutexGuard};
use ryujinx_graphics_gal::ShaderStage;

use crate::device::ForegroundCompiles;
use crate::driver_cache::DriverPipelineCache;
use crate::pipeline_cache::{ComputePipelineKey, create_compute_pipeline};

/// Stack size of the workers; shader compilers recurse deeply.
const WORKER_STACK_BYTES: usize = 8 * 1024 * 1024;

/// How often a paused worker checks whether the render thread is done compiling.
const FOREGROUND_POLL: Duration = Duration::from_millis(15);

/// How often a worker with a long queue saves what has been compiled so far.
const CHECKPOINT_INTERVAL: Duration = Duration::from_secs(60);

/// Number of workers for a CPU with `threads` hardware threads. They run during gameplay,
/// so most of the CPU has to stay free for the guest and the render thread.
const fn worker_limit(threads: usize) -> usize {
    if threads > 8 { 2 } else { 1 }
}

/// A compute pipeline to compile.
pub struct ComputeJob {
    /// Identifies the pipeline. The layout has to stay alive until the job is done.
    pub key: ComputePipelineKey,
    /// SPIR-V of the program, by stage.
    pub spirv: Arc<Vec<(ShaderStage, Vec<u8>)>>,
    /// Subgroup size the shader requires, if any.
    pub subgroup_size: Option<u32>,
}

#[derive(Default)]
struct PrewarmState {
    /// Jobs no worker has started, in request order.
    queue: VecDeque<ComputeJob>,
    /// Pipelines being compiled right now, on any thread.
    compiling: HashSet<ComputePipelineKey>,
    /// Compiled pipelines waiting for their first dispatch.
    ready: HashMap<ComputePipelineKey, vk::Pipeline>,
    /// Programs deleted while their pipeline was being compiled.
    deleted: HashSet<u64>,
    /// Running worker threads.
    workers: usize,
    /// Set at teardown: nothing new is started or kept.
    stopped: bool,
}

impl PrewarmState {
    /// Reserve `key` for the calling thread to compile. Returns `false` if that is
    /// already done or under way.
    fn begin(&mut self, key: ComputePipelineKey) -> bool {
        if self.stopped || self.ready.contains_key(&key) || !self.compiling.insert(key) {
            return false;
        }
        self.queue.retain(|job| job.key != key);
        true
    }

    /// Queue `job` unless its pipeline is already done, under way, or queued.
    fn push(&mut self, job: ComputeJob) -> bool {
        let known = self.stopped
            || self.ready.contains_key(&job.key)
            || self.compiling.contains(&job.key)
            || self.queue.iter().any(|queued| queued.key == job.key);
        if !known {
            self.queue.push_back(job);
        }
        !known
    }

    /// Start the oldest queued job.
    fn next_job(&mut self) -> Option<ComputeJob> {
        let job = self.queue.pop_front()?;
        self.compiling.insert(job.key);
        Some(job)
    }

    /// Record the outcome for a key reserved earlier. Returns the pipeline if nobody
    /// needs it anymore.
    fn finish(
        &mut self,
        key: ComputePipelineKey,
        pipeline: Option<vk::Pipeline>,
    ) -> Option<vk::Pipeline> {
        self.compiling.remove(&key);
        let deleted = self.deleted.remove(&key.program_id);
        let pipeline = pipeline?;
        if deleted || self.stopped {
            return Some(pipeline);
        }
        self.ready.insert(key, pipeline);
        None
    }

    /// Forget a deleted program and return its unused pipelines.
    fn evict(&mut self, program_id: u64) -> Vec<vk::Pipeline> {
        self.queue.retain(|job| job.key.program_id != program_id);
        if self
            .compiling
            .iter()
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
}

/// Compiles compute pipelines ahead of time and hands them to the render thread.
///
/// Workers only hold on to this type, never to the `VulkanDevice` that owns it. The
/// device calls [`Self::stop`] before it destroys anything they use.
pub struct ComputePrewarmer {
    device: ash::Device,
    /// Cache every compute pipeline is compiled against.
    cache: vk::PipelineCache,
    file: Arc<DriverPipelineCache>,
    /// Compiles on the render thread, which the workers make way for.
    foreground: Arc<ForegroundCompiles>,
    state: Mutex<PrewarmState>,
    /// Signaled when a compile finishes, a worker exits, or everything is canceled.
    changed: Condvar,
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
    pub fn new(
        device: ash::Device,
        cache: vk::PipelineCache,
        file: Arc<DriverPipelineCache>,
        foreground: Arc<ForegroundCompiles>,
    ) -> Self {
        Self {
            device,
            cache,
            file,
            foreground,
            state: Mutex::new(PrewarmState::default()),
            changed: Condvar::new(),
        }
    }

    /// Compile `job` on a worker, starting one unless [`worker_limit`] is reached.
    pub fn enqueue(self: &Arc<Self>, job: ComputeJob) {
        let limit = worker_limit(std::thread::available_parallelism().map_or(1, usize::from));
        let mut state = self.state.lock();
        if !state.push(job) || state.workers >= limit {
            return;
        }
        let worker = Arc::clone(self);
        // Without a thread the job stays queued until its first dispatch takes it over.
        if std::thread::Builder::new()
            .name("Ryujinx.VkCompute".to_owned())
            .stack_size(WORKER_STACK_BYTES)
            .spawn(move || worker.run())
            .is_ok()
        {
            state.workers += 1;
        }
    }

    /// Compile `job` on the calling thread, unless another thread already has it.
    pub fn compile_now(&self, job: &ComputeJob) {
        if self.state.lock().begin(job.key) {
            let pipeline = self.compile(job);
            self.finish(&mut self.state.lock(), job.key, pipeline);
        }
    }

    /// Get the pipeline for its first dispatch, waiting if it is being compiled.
    ///
    /// Returns `None` if nobody has started on it. The caller then compiles it and has
    /// to call [`Self::release`] afterwards.
    pub fn claim(&self, key: ComputePipelineKey) -> Option<vk::Pipeline> {
        let mut state = self.state.lock();
        while state.compiling.contains(&key) {
            self.changed.wait(&mut state);
        }
        let ready = state.ready.remove(&key);
        if ready.is_none() {
            state.begin(key);
        }
        ready
    }

    /// End a claim made by a [`Self::claim`] that returned `None`.
    pub fn release(&self, key: ComputePipelineKey) {
        self.finish(&mut self.state.lock(), key, None);
    }

    /// Forget a deleted program and return its unused pipelines for destruction.
    pub fn evict(&self, program_id: u64) -> Vec<vk::Pipeline> {
        self.state.lock().evict(program_id)
    }

    /// Whether any worker is running, be it compiling, saving, or paused.
    pub fn has_active_workers(&self) -> bool {
        self.state.lock().workers > 0
    }

    /// Drop all queued jobs, destroy pipelines that were never used, and start nothing
    /// new. Compiles that are already running go on.
    pub fn cancel(&self) {
        let mut state = self.state.lock();
        state.stopped = true;
        state.queue.clear();
        for (_, pipeline) in state.ready.drain() {
            // SAFETY: never handed out, so no command buffer uses it.
            unsafe { self.device.destroy_pipeline(pipeline, None) };
        }
        // Paused workers exit right away.
        self.changed.notify_all();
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
        state.workers == 0
    }

    /// Worker thread: compile queued jobs until none are left.
    fn run(&self) {
        ryujinx_common::system_interop::lower_current_thread_priority();
        let mut last_save = Instant::now();
        let mut worker = Worker {
            prewarm: self,
            state: self.state.lock(),
            compiling: None,
        };
        loop {
            while let Some(job) = self.next_job(&mut worker.state) {
                worker.compiling = Some(job.key);
                let pipeline = MutexGuard::unlocked(&mut worker.state, || self.compile(&job));
                worker.compiling = None;
                self.finish(&mut worker.state, job.key, pipeline);
                // Nothing else saves while there are workers, and a long queue takes them
                // minutes.
                if last_save.elapsed() >= CHECKPOINT_INTERVAL
                    && worker.state.compiling.is_empty()
                    && !worker.state.stopped
                {
                    MutexGuard::unlocked(&mut worker.state, || self.file.save());
                    last_save = Instant::now();
                }
            }
            // The last worker saves the wave, so the work survives a later crash.
            if worker.state.workers > 1 || worker.state.stopped || !self.file.has_unsaved() {
                break;
            }
            MutexGuard::unlocked(&mut worker.state, || self.file.save());
            if worker.state.queue.is_empty() {
                break;
            }
        }
    }

    /// Start the oldest queued job once the render thread is not compiling anything.
    /// Some drivers serialize compiles against the same cache, so a worker that kept
    /// going could hold up a frame for as long as its own pipeline takes.
    fn next_job(&self, state: &mut MutexGuard<'_, PrewarmState>) -> Option<ComputeJob> {
        while !state.queue.is_empty() && self.foreground.is_busy() {
            self.changed.wait_for(state, FOREGROUND_POLL);
        }
        state.next_job()
    }

    fn finish(
        &self,
        state: &mut PrewarmState,
        key: ComputePipelineKey,
        pipeline: Option<vk::Pipeline>,
    ) {
        if pipeline.is_some() {
            self.file.record_compiled();
        }
        if let Some(unused) = state.finish(key, pipeline) {
            // SAFETY: never handed out, so no command buffer uses it.
            unsafe { self.device.destroy_pipeline(unused, None) };
        }
        self.changed.notify_all();
    }

    fn compile(&self, job: &ComputeJob) -> Option<vk::Pipeline> {
        let (_, bytes) = job
            .spirv
            .iter()
            .find(|(stage, _)| *stage == ShaderStage::Compute)?;
        let words: Vec<u32> = bytes
            .chunks_exact(4)
            .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect();
        let info = vk::ShaderModuleCreateInfo::default().code(&words);
        // SAFETY: valid create info; destroyed below.
        let module = unsafe { self.device.create_shader_module(&info, None) }.ok()?;
        let in_use = self.file.begin_lto_compile();
        let pipeline = create_compute_pipeline(
            &self.device,
            self.cache,
            module,
            job.key.pipeline_layout,
            job.subgroup_size,
        );
        drop(in_use);
        // Pipelines do not refer to their module once created (Vulkan spec 10.1), and
        // dropping it right away frees the driver's copy of the SPIR-V.
        // SAFETY: `module` is not used anymore.
        unsafe { self.device.destroy_shader_module(module, None) };
        pipeline.ok()
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;
    use std::time::{Duration, Instant};

    use ash::vk::{self, Handle as _};
    use parking_lot::MutexGuard;
    use ryujinx_graphics_gal::ShaderStage;

    use super::{ComputeJob, ComputePrewarmer, PrewarmState, Worker, worker_limit};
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
            spirv: Arc::new(Vec::new()),
            subgroup_size: None,
        }
    }

    fn pipeline(raw: u64) -> vk::Pipeline {
        vk::Pipeline::from_raw(raw)
    }

    #[test]
    fn each_pipeline_is_compiled_once() {
        let mut state = PrewarmState::default();
        assert!(state.push(job(1)));
        assert!(!state.push(job(1)), "already queued");
        assert!(state.push(job(2)));

        // Another thread takes over 2 before a worker gets to it.
        assert!(state.begin(key(2)));
        assert_eq!(state.next_job().map(|job| job.key), Some(key(1)));
        assert!(state.next_job().is_none());
        assert!(!state.begin(key(1)), "a worker has it");
        assert!(!state.push(job(1)));

        assert_eq!(state.finish(key(1), Some(pipeline(10))), None);
        assert!(!state.begin(key(1)), "compiled");
        // A failed compile may be tried again.
        assert_eq!(state.finish(key(2), None), None);
        assert!(state.begin(key(2)));
    }

    #[test]
    fn deleted_programs_leave_nothing_behind() {
        let mut state = PrewarmState::default();
        for id in 1..=3 {
            assert!(state.push(job(id)));
        }
        assert_eq!(state.next_job().map(|job| job.key), Some(key(1)));
        assert_eq!(state.next_job().map(|job| job.key), Some(key(2)));
        assert_eq!(state.finish(key(1), Some(pipeline(10))), None);

        assert_eq!(state.evict(1), [pipeline(10)], "compiled");
        assert!(state.evict(2).is_empty(), "still compiling");
        assert!(state.evict(3).is_empty(), "still queued");
        assert_eq!(state.finish(key(2), Some(pipeline(20))), Some(pipeline(20)));
        assert!(state.queue.is_empty() && state.ready.is_empty() && state.deleted.is_empty());
    }

    /// A prewarmer without a GPU. Its device must not be called, which holds for jobs
    /// from [`job`] because they fail for lack of a compute stage.
    fn prewarmer(foreground: &Arc<ForegroundCompiles>) -> Arc<ComputePrewarmer> {
        // SAFETY: no function of the device is ever called.
        let device = unsafe { ash::Device::load_with(|_| std::ptr::null(), vk::Device::null()) };
        let cache = vk::PipelineCache::null();
        let file = Arc::new(DriverPipelineCache::new(device.clone(), cache, cache));
        Arc::new(ComputePrewarmer::new(
            device,
            cache,
            file,
            Arc::clone(foreground),
        ))
    }

    #[test]
    fn few_workers_run_during_gameplay() {
        assert_eq!([1, 6, 8].map(worker_limit), [1; 3]);
        assert_eq!([9, 16, 64].map(worker_limit), [2; 3]);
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
        // The render thread still gets the pipeline it needs without waiting.
        assert!(prewarm.claim(key(2)).is_none());
        prewarm.release(key(2));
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
            worker.compiling = worker.state.next_job().map(|job| job.key);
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
        let path = dir.join("vulkan_pso.bin");
        device.set_pipeline_cache_path(path.clone());

        // Stand in for a worker that the driver does not return from.
        let prewarm = Arc::clone(device.compute_prewarm());
        prewarm.state.lock().workers = 1;
        let compiling = prewarm.file.begin_lto_compile();
        device.save_pipeline_cache();
        assert!(path.exists(), "a flush saves what it can");
        std::fs::remove_file(&path).expect("remove");

        let started = Instant::now();
        drop(device);
        assert!(started.elapsed() < Duration::from_secs(10));
        assert!(path.exists(), "saved without the busy cache");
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
        let spirv = Arc::new(vec![(ShaderStage::Compute, bytes)]);
        let key = |program_id| ComputePipelineKey {
            program_id,
            pipeline_layout,
        };
        let job = |program_id| ComputeJob {
            key: key(program_id),
            spirv: Arc::clone(&spirv),
            subgroup_size: None,
        };
        let prewarm = device.compute_prewarm();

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
}
