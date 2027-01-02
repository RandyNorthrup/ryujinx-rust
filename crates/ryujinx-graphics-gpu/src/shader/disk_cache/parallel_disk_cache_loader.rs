// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! Parallel shader cache loader.
//!
//! Loads and recompiles shaders from the disk cache using multiple threads.
//! Host binary programs are validated in the main thread while guest code is
//! translated in parallel on worker threads.

use std::borrow::Cow;
use std::collections::BTreeMap;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicI32, AtomicUsize, Ordering};
use std::sync::mpsc::{self, Receiver, SyncSender};
use std::thread;
use std::time::{Duration, Instant};

use parking_lot::Mutex;
use tracing::{error, info, warn};

use ryujinx_graphics_gal::types::{Capabilities, TargetApi};
use ryujinx_graphics_gal::{Program, ProgramLinkStatus, Renderer, ShaderInfo, ShaderSource};
use ryujinx_graphics_shader::program::ShaderProgram;
use ryujinx_graphics_shader::translation::target::TranslationFlags;
use ryujinx_graphics_shader::translation::translation_options::TranslationOptions;
use ryujinx_graphics_shader::translation::translator;
use ryujinx_graphics_shader::translation::translator_context::TranslatorContext;

use crate::shader::disk_cache::{
    DiskCacheGpuAccessor, DiskCacheHostStorage, DiskCacheLoadResult, GuestCodeAndCbData,
};
use crate::shader::shader_cache::DEFAULT_FLAGS;
use crate::shader::{
    CachedShaderProgram, CachedShaderStage, ComputeShaderCacheHashTable, ResourceCounts,
    ShaderCacheHashTable, ShaderCacheState, ShaderInfoBuilder, ShaderSpecializationState,
};

use super::{pack_shader_binaries, unpack_shader_binaries};

/// Number of worker threads for async guest shader translation.
fn translation_thread_count() -> usize {
    std::thread::available_parallelism().map_or(4, |n| n.get().clamp(1, 8))
}

/// Constants for shader stages.
const SHADER_STAGES: usize = 5;

/// Time that loading may spend on pre-warming the pipelines of each kind
/// (compute, graphics) before the rest is left to a background thread. Enough to look up
/// the thousands of shaders of a large game that the driver's cache already has.
const PREWARM_BUDGET: Duration = Duration::from_millis(10_000);

/// Logical-core threshold at or below which startup pre-warming clamps its
/// worker threads more tightly so gameplay/OS threads keep headroom.
const PREWARM_LOW_CORE_THRESHOLD: usize = 6;

/// Maximum VRAM budget (MiB) treated as a small (~4 GiB) GPU for early startup
/// pre-warm cutoff.
const PREWARM_LOW_VRAM_MAX_BUDGET_MIB: u64 = 4608;

/// VRAM usage percentage at which startup pre-warming breaks out early on small
/// GPUs so startup never saturates 4 GiB VRAM.
const PREWARM_LOW_VRAM_STOP_PERCENT: u64 = 75;

/// Number of compiled pipelines between VRAM pressure checks during startup
/// pre-warming.
const PREWARM_VRAM_CHECK_INTERVAL: usize = 32;

/// Number of compute programs that are handed over to the backend at a time while the
/// game runs, before it is the turn of as many graphics programs.
const LEFTOVER_BATCH: usize = 16;

/// Selects the number of startup pre-warm worker threads for `logical_cores`
/// and `total_entries`.
fn prewarm_worker_threads(logical_cores: usize, total_entries: usize) -> usize {
    let workers = if logical_cores <= PREWARM_LOW_CORE_THRESHOLD {
        (logical_cores / 2).clamp(1, 3)
    } else {
        (logical_cores / 2).clamp(2, 8)
    };
    workers.min(total_entries)
}

/// Returns `true` when startup pre-warming should stop early on a small
/// (`<= 4608 MiB`) GPU to avoid saturating VRAM before gameplay begins.
const fn should_stop_prewarm_for_vram(used_mib: u64, budget_mib: u64) -> bool {
    budget_mib > 0
        && budget_mib <= PREWARM_LOW_VRAM_MAX_BUDGET_MIB
        && used_mib.saturating_mul(100) >= budget_mib.saturating_mul(PREWARM_LOW_VRAM_STOP_PERCENT)
}

// ---------------------------------------------------------------------------
// Internal types
// ---------------------------------------------------------------------------

/// Program entry in the validation queue.
struct ProgramEntry<R: Renderer> {
    /// Cached shader program (long-lived stages have `cb1_data = None`).
    cached_program: Arc<CachedShaderProgram>,
    /// Host program object being compiled (shared with `cached_program.host_program`).
    host_program: Arc<R::Program>,
    /// Optional binary code (SPIR-V). If present, used instead of backend binary.
    binary_code: Option<Vec<u8>>,
    /// Transient per-stage CB1 bytes retained only for startup link-fallback
    /// recompilation and disk-cache rebuild, dropped before `load_shaders` ends.
    stage_cb1: Vec<Option<Vec<u8>>>,
    /// Program index in the cache.
    program_index: usize,
    /// Whether this is a compute shader.
    is_compute: bool,
    /// Whether this is from a host binary (vs. recompiled from guest).
    is_binary: bool,
}

/// A program that was loaded, the size of its host binary, that binary if it cannot
/// be taken from the program itself or is not in the host cache yet, and transient
/// per-stage CB1 data kept only until `rebuild_cache` finishes.
type LoadedProgram = (
    Arc<CachedShaderProgram>,
    usize,
    Option<Vec<u8>>,
    Vec<Option<Vec<u8>>>,
);

/// Translated shader waiting for host compilation.
struct ProgramCompilation {
    /// Translated shader stages.
    translated_stages: Vec<ShaderProgram>,
    /// Cached shader stages for the program (`cb1_data` already stripped).
    shaders: Vec<Option<CachedShaderStage>>,
    /// Transient per-stage CB1 bytes for `rebuild_cache`.
    stage_cb1: Vec<Option<Vec<u8>>>,
    /// Specialization state for the new compilation.
    specialization_state: ShaderSpecializationState,
    /// Program index.
    program_index: usize,
    /// Whether compute shader.
    is_compute: bool,
}

/// Guest code queued for async translation.
struct AsyncProgramTranslation {
    /// Guest shader code + CB1 data for each stage.
    guest_shaders: Vec<Option<GuestCodeAndCbData>>,
    /// Original specialization state.
    specialization_state: ShaderSpecializationState,
    /// Program index.
    program_index: usize,
    /// Whether compute shader.
    is_compute: bool,
}

/// A program in a [`PrewarmQueue`].
#[derive(Clone)]
struct QueuedProgram {
    /// Position among the programs of its kind in the disk cache, which lists them in
    /// the order in which the game first used them.
    program_index: usize,
    /// Sample count to compile the pipeline for (always 1 for compute).
    samples: u32,
    program: Arc<dyn Program>,
}

/// Pipelines waiting to be pre-warmed, shared by the threads doing so.
pub struct PrewarmQueue {
    /// Programs in the order in which they are taken.
    programs: Vec<QueuedProgram>,
    /// Index of the next program that nobody took yet.
    next: AtomicUsize,
}

impl PrewarmQueue {
    /// Creates a queue out of `(SPIR-V size, samples, program)` entries, which have to
    /// be in the order of the disk cache.
    ///
    /// Small programs compile fastest, so taking them first warms as many as
    /// possible within the budget.
    fn new(entries: Vec<(usize, u32, Arc<dyn Program>)>) -> Self {
        let mut programs: Vec<_> = entries
            .into_iter()
            .enumerate()
            .map(|(program_index, (size, samples, program))| {
                let program = QueuedProgram {
                    program_index,
                    samples,
                    program,
                };
                (size, program)
            })
            .collect();
        programs.sort_by_key(|(size, _)| *size);
        Self {
            programs: programs.into_iter().map(|(_, program)| program).collect(),
            next: AtomicUsize::new(0),
        }
    }

    /// Creates a queue of the programs that nobody took, for compiling them while the
    /// game runs. It will need those first that it needed first before.
    fn leftovers(&self) -> Self {
        let taken = self.programs.len() - self.remaining();
        let mut programs = self.programs[taken..].to_vec();
        programs.sort_by_key(|program| program.program_index);
        Self {
            programs,
            next: AtomicUsize::new(0),
        }
    }

    /// Takes the next program along with its sample count.
    fn take_next(&self) -> Option<(&dyn Program, u32)> {
        let index = self.next.fetch_add(1, Ordering::Relaxed);
        self.programs
            .get(index)
            .map(|entry| (entry.program.as_ref(), entry.samples))
    }

    /// Passes up to `count` programs to `compile` one by one, until `cancel` is set.
    fn drain(&self, count: usize, cancel: &AtomicBool, compile: impl Fn(&dyn Program, u32)) {
        for _ in 0..count {
            if cancel.load(Ordering::Acquire) {
                break;
            }
            let Some((program, samples)) = self.take_next() else {
                break;
            };
            compile(program, samples);
        }
    }

    /// Number of programs that nobody took yet.
    fn remaining(&self) -> usize {
        self.programs
            .len()
            .saturating_sub(self.next.load(Ordering::Relaxed))
    }
}

/// Programs that were not pre-warmed while loading, because [`PREWARM_BUDGET`] elapsed.
#[derive(Default)]
pub struct PrewarmLeftovers {
    compute: Option<Arc<PrewarmQueue>>,
    graphics: Option<Arc<PrewarmQueue>>,
}

impl PrewarmLeftovers {
    /// Number of `(compute, graphics)` programs that nobody took yet.
    #[must_use]
    pub fn remaining(&self) -> (usize, usize) {
        let count = |queue: &Option<Arc<PrewarmQueue>>| queue.as_ref().map_or(0, |q| q.remaining());
        (count(&self.compute), count(&self.graphics))
    }

    /// Hands all programs over to the backend, until `cancel` is set.
    ///
    /// The backend only queues them here. Its workers pace the compiles, and they can
    /// only bring forward what they know about, so this neither waits between programs
    /// nor leaves one kind for last.
    pub fn enqueue(&self, cancel: &AtomicBool) {
        while !cancel.load(Ordering::Acquire) && self.remaining() != (0, 0) {
            if let Some(queue) = &self.compute {
                queue.drain(LEFTOVER_BATCH, cancel, |program, _| {
                    program.prewarm_compute_pipeline_background();
                });
            }
            if let Some(queue) = &self.graphics {
                queue.drain(LEFTOVER_BATCH, cancel, |program, samples| {
                    program.prewarm_graphics_pipeline_background(samples);
                });
            }
        }
    }
}

/// Callback type for state change notifications.
pub type StateChangeCallback = dyn Fn(ShaderCacheState, i32, i32) + Send + Sync;

// ---------------------------------------------------------------------------
// ParallelDiskCacheLoader
// ---------------------------------------------------------------------------

/// Loads shaders from the disk cache in parallel.
///
/// The loader reads shared cache entries, attempts to load host binaries,
/// and falls back to guest code recompilation on worker threads when the
/// host binary is missing or fails to link.
pub struct ParallelDiskCacheLoader<R: Renderer> {
    capabilities: Arc<Capabilities>,
    renderer: Arc<R>,
    graphics_cache: Arc<Mutex<ShaderCacheHashTable>>,
    compute_cache: Arc<Mutex<ComputeShaderCacheHashTable>>,
    host_storage: DiskCacheHostStorage,
    cancelled: Arc<AtomicBool>,
    state_change_callback: Arc<StateChangeCallback>,

    validation_queue: Vec<ProgramEntry<R>>,
    compilation_queue: Arc<Mutex<Vec<ProgramCompilation>>>,
    async_translation_sender: Option<SyncSender<AsyncProgramTranslation>>,
    program_list: BTreeMap<usize, LoadedProgram>,

    backend_parallel_compile_threads: usize,
    compiled_count: Arc<AtomicI32>,
    total_count: i32,
    needs_host_regen: bool,
    is_ampere: bool,

    /// Number of shaders that failed to compile.
    pub error_count: i32,
}

impl<R: Renderer + 'static> ParallelDiskCacheLoader<R> {
    /// Creates a new parallel disk cache loader.
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        capabilities: Arc<Capabilities>,
        renderer: Arc<R>,
        graphics_cache: Arc<Mutex<ShaderCacheHashTable>>,
        compute_cache: Arc<Mutex<ComputeShaderCacheHashTable>>,
        host_storage: DiskCacheHostStorage,
        state_change_callback: Arc<StateChangeCallback>,
        cancelled: Arc<AtomicBool>,
        is_ampere: bool,
    ) -> Self {
        let threads = translation_thread_count();

        Self {
            capabilities,
            renderer,
            graphics_cache,
            compute_cache,
            host_storage,
            cancelled,
            state_change_callback,
            validation_queue: Vec::new(),
            compilation_queue: Arc::new(Mutex::new(Vec::new())),
            async_translation_sender: None,
            program_list: BTreeMap::new(),
            backend_parallel_compile_threads: threads,
            compiled_count: Arc::new(AtomicI32::new(0)),
            total_count: 0,
            needs_host_regen: false,
            is_ampere,
            error_count: 0,
        }
    }

    /// Whether the loader is still active (not cancelled).
    #[must_use]
    pub fn active(&self) -> bool {
        !self.cancelled.load(Ordering::Relaxed)
    }

    /// Loads all shaders from the cache.
    ///
    /// This is the main entry point. It spawns worker threads for guest code
    /// translation and processes host binary validation on the calling thread.
    /// Returns the programs that are left to pre-warm if `PREWARM_BUDGET` elapsed
    /// before all of them were compiled.
    pub fn load_shaders(&mut self) -> PrewarmLeftovers {
        let thread_count = translation_thread_count();
        let (tx, rx) = mpsc::sync_channel::<AsyncProgramTranslation>(thread_count);
        self.async_translation_sender = Some(tx);
        let rx = Arc::new(Mutex::new(rx));

        let program_count = self.host_storage.get_program_count() as i32;
        if program_count == 0 {
            self.finish_prewarm();
            (self.state_change_callback)(ShaderCacheState::Loaded, 0, 0);
            return PrewarmLeftovers::default();
        }
        self.compiled_count.store(0, Ordering::Relaxed);
        self.total_count = program_count;

        (self.state_change_callback)(ShaderCacheState::Start, 0, program_count);
        info!("Loading {} shaders from the cache...", program_count);

        // Spawn worker threads.
        let mut workers = Vec::with_capacity(thread_count);
        let is_ampere = self.is_ampere;
        for index in 0..thread_count {
            let rx = rx.clone();
            let cancelled = self.cancelled.clone();
            let capabilities = self.capabilities.clone();
            let compilation_queue = self.compilation_queue.clone();

            let handle = thread::Builder::new()
                .name(format!("GPU.AsyncTranslation.{index}"))
                .stack_size(8 * 1024 * 1024)
                .spawn(move || {
                    Self::process_async_queue(
                        rx,
                        &cancelled,
                        &capabilities,
                        &compilation_queue,
                        is_ampere,
                    );
                })
                .expect("failed to spawn translation thread");
            workers.push(handle);
        }

        // Load shared entries and host code.
        self.load_from_storage();

        // Signal workers to stop.
        drop(self.async_translation_sender.take());

        // Wait for all workers.
        for handle in workers {
            let _ = handle.join();
        }

        self.check_compilation_blocking();

        if self.needs_host_regen && self.active() {
            self.rebuild_cache();
        }

        // Release all transient startup CB1 buffers before pipeline pre-warming
        // so they never persist past cache initialization.
        for (_, _, _, stage_cb1) in self.program_list.values_mut() {
            stage_cb1.clear();
            stage_cb1.shrink_to_fit();
        }

        // Pre-warm the cached pipelines before gameplay begins. Those already in
        // `vulkan_pso.bin` take 1 to 10 ms each even for 300 KiB shaders. If the driver
        // can tell that one is missing, the backend queues it for its background
        // workers. Otherwise it is compiled here. The budget keeps startup snappy either
        // way.
        let mut leftovers = PrewarmLeftovers::default();
        if self.active() && self.capabilities.api == TargetApi::Vulkan {
            let compute_entries = Self::compute_prewarm_entries(self.program_list.values());
            let graphics_entries = Self::graphics_prewarm_entries(self.program_list.values());
            leftovers.compute = self.prewarm("compute", compute_entries, |program, _| {
                program.prewarm_compute_pipeline();
            });
            leftovers.graphics = self.prewarm("graphics", graphics_entries, |program, samples| {
                program.prewarm_graphics_pipeline(samples);
            });
            // When leftover shaders remain to be queued asynchronously by
            // `ShaderCache::initialize`, defer `finish_prewarm()` until after
            // `leftovers.enqueue()` so `finish_startup_lookup()` sees the full
            // graphics/compute prewarm queue.
            if leftovers.remaining() == (0, 0) {
                self.finish_prewarm();
            }
        }

        info!("Shader cache loaded.");
        (self.state_change_callback)(ShaderCacheState::Loaded, program_count, program_count);
        leftovers
    }

    // -------------------------------------------------------------------
    // Pipeline pre-warming
    // -------------------------------------------------------------------

    /// Tells the backend that no more programs will be pre-warmed while loading. It
    /// either saves what was compiled, or starts to compile what it found missing.
    fn finish_prewarm(&self) {
        if self.capabilities.api == TargetApi::Vulkan {
            self.renderer.flush_caches();
        }
    }

    /// Collects the non-HMMA compute programs to pre-warm.
    fn compute_prewarm_entries<'a>(
        programs: impl Iterator<Item = &'a LoadedProgram>,
    ) -> Vec<(usize, u32, Arc<dyn Program>)> {
        programs
            .filter(|(prog, ..)| prog.shaders.len() == 1 && !prog.uses_hmma)
            .map(|(prog, host_bin_len, ..)| (*host_bin_len, 1, Arc::clone(&prog.host_program)))
            .collect()
    }

    /// Collects the graphics programs to pre-warm. Programs that run their vertex
    /// stage as compute have no graphics pipeline of the guest's own shaders.
    fn graphics_prewarm_entries<'a>(
        programs: impl Iterator<Item = &'a LoadedProgram>,
    ) -> Vec<(usize, u32, Arc<dyn Program>)> {
        programs
            .filter(|(prog, ..)| prog.shaders.len() > 1 && prog.vertex_as_compute.is_none())
            .map(|(prog, host_bin_len, ..)| {
                let samples = prog
                    .specialization_state
                    .pipeline_state
                    .map_or(1, |p| p.samples_count.max(1) as u32);
                (*host_bin_len, samples, Arc::clone(&prog.host_program))
            })
            .collect()
    }

    /// Runs `compile` for `entries` in parallel for up to [`PREWARM_BUDGET`].
    ///
    /// Returns what is left by then, in the order in which the game first used it.
    fn prewarm(
        &self,
        kind: &str,
        entries: Vec<(usize, u32, Arc<dyn Program>)>,
        compile: fn(&dyn Program, u32),
    ) -> Option<Arc<PrewarmQueue>> {
        if entries.is_empty() || !self.active() {
            return None;
        }
        let start = Instant::now();
        let deadline = start + PREWARM_BUDGET;
        let total = entries.len();
        let queue = Arc::new(PrewarmQueue::new(entries));
        let (initial_used_mib, initial_budget_mib) = self.renderer.vram_usage_mib();
        if should_stop_prewarm_for_vram(initial_used_mib, initial_budget_mib) {
            info!(
                used_mib = initial_used_mib,
                budget_mib = initial_budget_mib,
                "Stopped startup {kind} pre-warm early (0/{total}) due to low VRAM headroom."
            );
            return Some(Arc::new(queue.leftovers()));
        }
        let warmed = Arc::new(AtomicUsize::new(0));
        let vram_stopped = Arc::new(AtomicBool::new(false));
        let logical_cores = thread::available_parallelism().map_or(8, std::num::NonZeroUsize::get);
        let num_threads = prewarm_worker_threads(logical_cores, total);
        let mut workers = Vec::with_capacity(num_threads);
        for w in 0..num_threads {
            let queue = Arc::clone(&queue);
            let cancelled = Arc::clone(&self.cancelled);
            let warmed = Arc::clone(&warmed);
            let vram_stopped = Arc::clone(&vram_stopped);
            let renderer = Arc::clone(&self.renderer);
            if let Ok(h) = thread::Builder::new()
                .name(format!("GPU.Prewarm.{w}"))
                .stack_size(8 * 1024 * 1024)
                .spawn(move || {
                    while !cancelled.load(Ordering::Relaxed)
                        && !vram_stopped.load(Ordering::Relaxed)
                        && Instant::now() < deadline
                    {
                        let Some((program, samples)) = queue.take_next() else {
                            break;
                        };
                        compile(program, samples);
                        let done = warmed.fetch_add(1, Ordering::Relaxed) + 1;
                        if done % PREWARM_VRAM_CHECK_INTERVAL == 0 {
                            let (used_mib, budget_mib) = renderer.vram_usage_mib();
                            if should_stop_prewarm_for_vram(used_mib, budget_mib) {
                                vram_stopped.store(true, Ordering::Relaxed);
                                break;
                            }
                        }
                    }
                })
            {
                workers.push(h);
            }
        }
        for h in workers {
            let _ = h.join();
        }
        if vram_stopped.load(Ordering::Relaxed) {
            let (used_mib, budget_mib) = self.renderer.vram_usage_mib();
            info!(
                used_mib,
                budget_mib,
                "Stopped startup {kind} pre-warm early at {}/{total} pipelines across {num_threads} threads in {:.1}ms due to low VRAM headroom.",
                warmed.load(Ordering::Relaxed),
                start.elapsed().as_secs_f64() * 1000.0
            );
        } else {
            info!(
                "Pre-warm pass went through {}/{total} {kind} pipelines across {num_threads} threads in {:.1}ms.",
                warmed.load(Ordering::Relaxed),
                start.elapsed().as_secs_f64() * 1000.0
            );
        }
        (self.active() && queue.remaining() > 0).then(|| Arc::new(queue.leftovers()))
    }

    // -------------------------------------------------------------------
    // Storage loading
    // -------------------------------------------------------------------

    /// Reads entries from storage and queues them for loading.
    fn load_from_storage(&mut self) {
        let entries = match self.host_storage.load_shared_entries() {
            Ok((codegen_matches, entries)) => {
                if !codegen_matches {
                    self.needs_host_regen = true;
                }
                entries
            }
            Err(e) => {
                let is_no_access = e.result == DiskCacheLoadResult::NoAccess;
                warn!("Error loading shader cache: {e}");
                if !is_no_access {
                    self.needs_host_regen = true;
                }
                return;
            }
        };

        let expected_timestamp = self.host_storage.get_shared_timestamp();
        let mut host_toc_file = None;
        let mut host_data_file = None;

        for entry in entries {
            if !self.active() {
                break;
            }

            // Try to load host binary.
            let host_entry = if self.needs_host_regen {
                None
            } else {
                match self.host_storage.read_host_code(
                    &self.capabilities,
                    &entry.guest_shaders,
                    entry.program_index,
                    expected_timestamp,
                    &mut host_toc_file,
                    &mut host_data_file,
                ) {
                    Ok(he) => he,
                    Err(e) => {
                        warn!("Error reading host shader code: {e}");
                        self.needs_host_regen = true;
                        None
                    }
                }
            };

            if let Some(host) = host_entry {
                self.queue_host_program(
                    host,
                    &entry.guest_shaders,
                    entry.specialization_state,
                    entry.program_index,
                    entry.is_compute,
                );
            } else {
                self.queue_guest_program(
                    entry.guest_shaders,
                    entry.specialization_state,
                    entry.program_index,
                    entry.is_compute,
                );
            }

            self.check_compilation();
        }
    }

    // -------------------------------------------------------------------
    // Queuing
    // -------------------------------------------------------------------

    /// Queues a host binary program for compilation and validation.
    fn queue_host_program(
        &mut self,
        host_entry: super::HostCacheEntry,
        guest_shaders: &[Option<GuestCodeAndCbData>],
        spec_state: ShaderSpecializationState,
        program_index: usize,
        is_compute: bool,
    ) {
        // Build CachedShaderStage array from host entry, stripping `cb1_data`
        // out of long-lived stages into a transient `stage_cb1` list used only
        // for startup link-failure fallback and `rebuild_cache`.
        let mut stage_cb1: Vec<Option<Vec<u8>>> = Vec::with_capacity(host_entry.shaders.len());
        let shaders: Vec<Option<CachedShaderStage>> = host_entry
            .shaders
            .into_iter()
            .enumerate()
            .map(|(i, stage_opt)| {
                if let Some(mut stage) = stage_opt {
                    stage_cb1.push(stage.cb1_data.take());
                    Some(stage)
                } else if let Some(Some(guest)) = guest_shaders.get(i) {
                    stage_cb1.push(Some(guest.cb1_data.clone()));
                    // Keep guest code for potential recompilation.
                    Some(CachedShaderStage::new_shared(
                        None,
                        Some(Arc::clone(&guest.code)),
                        None,
                    ))
                } else {
                    stage_cb1.push(None);
                    None
                }
            })
            .collect();

        let has_fragment = shaders.last().is_some_and(std::option::Option::is_some);

        let shader_info =
            build_shader_info_from_stages(&self.capabilities, &shaders, &spec_state, true);
        let host_program = if self.capabilities.api == TargetApi::Vulkan {
            if let Some(sources) = unpack_shader_binaries(&host_entry.host_code) {
                Arc::new(self.renderer.create_program(&sources, shader_info))
            } else {
                Arc::new(self.renderer.load_program_binary(
                    &host_entry.host_code,
                    has_fragment,
                    shader_info,
                ))
            }
        } else {
            Arc::new(self.renderer.load_program_binary(
                &host_entry.host_code,
                has_fragment,
                shader_info,
            ))
        };

        let cached = Arc::new(CachedShaderProgram::new(
            Arc::clone(&host_program) as Arc<dyn Program>,
            spec_state,
            shaders,
        ));

        self.enqueue_for_validation(ProgramEntry {
            cached_program: cached,
            host_program,
            binary_code: Some(host_entry.host_code),
            stage_cb1,
            program_index,
            is_compute,
            is_binary: true,
        });
    }

    /// Queues guest shader code for async translation.
    fn queue_guest_program(
        &mut self,
        guest_shaders: Vec<Option<GuestCodeAndCbData>>,
        spec_state: ShaderSpecializationState,
        program_index: usize,
        is_compute: bool,
    ) {
        if let Some(ref tx) = self.async_translation_sender {
            let _ = tx.send(AsyncProgramTranslation {
                guest_shaders,
                specialization_state: spec_state,
                program_index,
                is_compute,
            });
        }
    }

    // -------------------------------------------------------------------
    // Compilation processing
    // -------------------------------------------------------------------

    /// Checks compilation status of queued programs (non-blocking).
    fn check_compilation(&mut self) {
        self.process_compilation_queue();

        // Process programs that already finished compiling.
        while let Some(entry) = self.validation_queue.first() {
            let result = entry.host_program.check_program_link(false);
            if result == ProgramLinkStatus::Incomplete {
                break;
            }
            let entry = self.validation_queue.remove(0);
            self.process_compiled_program(entry, result, true);
        }
    }

    /// Waits for all programs to finish compiling (blocking).
    fn check_compilation_blocking(&mut self) {
        self.process_compilation_queue();

        while !self.validation_queue.is_empty() && self.active() {
            let entry = self.validation_queue.remove(0);
            let result = entry.host_program.check_program_link(true);
            self.process_compiled_program(entry, result, false);
        }
    }

    /// Processes a compiled program result.
    fn process_compiled_program(
        &mut self,
        entry: ProgramEntry<R>,
        result: ProgramLinkStatus,
        async_compile: bool,
    ) {
        if result == ProgramLinkStatus::Success {
            if entry.is_compute {
                self.compute_cache.lock().add(entry.cached_program.clone());
            } else {
                self.graphics_cache.lock().add(entry.cached_program.clone());
            }

            if !entry.is_binary {
                self.needs_host_regen = true;
            }

            let binary_code = entry
                .binary_code
                .unwrap_or_else(|| entry.host_program.get_binary());
            let binary_len = binary_code.len();

            // Vulkan programs hold on to their SPIR-V. Another copy of each would add up to
            // hundreds of MiB while the pipelines are pre-warmed.
            let is_kept = !entry.is_binary || self.capabilities.api != TargetApi::Vulkan;
            let binary_code = is_kept.then_some(binary_code);

            self.program_list.insert(
                entry.program_index,
                (
                    entry.cached_program,
                    binary_len,
                    binary_code,
                    entry.stage_cb1,
                ),
            );
            self.signal_compiled();
        } else if entry.is_binary {
            // Host binary failed -- try recompiling from guest code.
            let program = entry.cached_program;
            let stage_cb1 = entry.stage_cb1;

            let guest_shaders: Vec<Option<GuestCodeAndCbData>> = program
                .shaders
                .iter()
                .enumerate()
                .map(|(i, s)| {
                    s.as_ref().map(|shader| {
                        let cb1 = stage_cb1
                            .get(i)
                            .and_then(Option::clone)
                            .or_else(|| shader.cb1_data.clone())
                            .unwrap_or_default();
                        GuestCodeAndCbData::new(
                            shader.code.clone().unwrap_or_else(|| Arc::from(Vec::new())),
                            cb1,
                        )
                    })
                })
                .collect();

            if async_compile {
                self.queue_guest_program(
                    guest_shaders,
                    program.specialization_state.clone(),
                    entry.program_index,
                    entry.is_compute,
                );
            } else {
                Self::recompile_from_guest_code(
                    RecompileContext {
                        capabilities: &self.capabilities,
                        compilation_queue: &self.compilation_queue,
                        compiled_count: &self.compiled_count,
                        total_count: self.total_count,
                        is_ampere: self.is_ampere,
                    },
                    &guest_shaders,
                    &program.specialization_state,
                    entry.program_index,
                    entry.is_compute,
                );
                self.process_compilation_queue();
            }
        } else {
            // Both host and guest compilation failed.
            self.error_count += 1;
            self.signal_compiled();
        }
    }

    /// Processes queued compilations from the worker threads.
    fn process_compilation_queue(&mut self) {
        let compilations: Vec<ProgramCompilation> = {
            let mut queue = self.compilation_queue.lock();
            queue.drain(..).collect()
        };

        for compilation in compilations {
            if !self.active() {
                break;
            }

            let shader_sources = create_shader_sources(&compilation.translated_stages);

            let mut info_builder = ShaderInfoBuilder::new(
                (*self.capabilities).clone(),
                compilation
                    .specialization_state
                    .transform_feedback_descriptors
                    .is_some(),
                false,
            );

            for stage in &compilation.translated_stages {
                info_builder.add_stage_info(&stage.info, false);
            }

            let info = info_builder.build(compilation.specialization_state.pipeline_state, true);

            let host_program = Arc::new(self.renderer.create_program(&shader_sources, info));

            let cached = Arc::new(CachedShaderProgram::new(
                Arc::clone(&host_program) as Arc<dyn Program>,
                compilation.specialization_state,
                compilation.shaders,
            ));

            // For Vulkan, binary = packed SPIR-V; other APIs get it after compilation.
            let binary_code = if self.capabilities.api == TargetApi::Vulkan {
                Some(pack_shader_binaries(&shader_sources))
            } else {
                None
            };

            self.enqueue_for_validation(ProgramEntry {
                cached_program: cached,
                host_program,
                binary_code,
                stage_cb1: compilation.stage_cb1,
                program_index: compilation.program_index,
                is_compute: compilation.is_compute,
                is_binary: false,
            });
        }
    }

    /// Enqueues a program for validation, throttling to avoid driver crashes.
    fn enqueue_for_validation(&mut self, entry: ProgramEntry<R>) {
        self.validation_queue.push(entry);

        if self.validation_queue.len() >= self.backend_parallel_compile_threads {
            if let Some(oldest) = self.validation_queue.first() {
                let _ = oldest.host_program.check_program_link(true);
            }
            let entry = self.validation_queue.remove(0);
            let result = entry.host_program.check_program_link(true);
            self.process_compiled_program(entry, result, false);
        }
    }

    /// Increments the compiled count and fires the callback.
    fn signal_compiled(&self) {
        let done = self.compiled_count.fetch_add(1, Ordering::Relaxed) + 1;
        if done % 250 == 0 && done < self.total_count {
            info!(
                "Shader cache progress: {}/{} shaders loaded...",
                done, self.total_count
            );
        }
        (self.state_change_callback)(ShaderCacheState::Loading, done, self.total_count);
    }

    // -------------------------------------------------------------------
    // Cache rebuild
    // -------------------------------------------------------------------

    /// Rebuilds the shared and host cache files from successfully compiled programs.
    /// Their binaries and transient CB1 buffers were only kept for this, so they are
    /// dropped afterwards.
    fn rebuild_cache(&mut self) {
        let result = self.rebuild_cache_inner();
        if let Err(e) = result {
            warn!("Error rebuilding shader cache: {e}");
        }
        for (_, _, binary_code, stage_cb1) in self.program_list.values_mut() {
            *binary_code = None;
            stage_cb1.clear();
            stage_cb1.shrink_to_fit();
        }
    }

    fn rebuild_cache_inner(&mut self) -> Result<(), Box<dyn std::error::Error>> {
        self.host_storage.clear_shared_cache()?;
        self.host_storage.clear_host_cache(&self.capabilities)?;

        if self.program_list.is_empty() {
            self.host_storage.clear_guest_cache()?;
            info!("Shader cache deleted due to corruption.");
        } else {
            let count = self.program_list.len() as i32;
            (self.state_change_callback)(ShaderCacheState::Packaging, 0, count);
            info!("Rebuilding {} shaders...", count);

            let mut streams = self.host_storage.get_output_streams(&self.capabilities)?;
            let mut packaged = 0i32;
            let mut has_host_code = true;

            for (program, _, binary_code, stage_cb1) in self.program_list.values() {
                if !self.active() {
                    break;
                }

                let binary_code: Cow<'_, [u8]> = binary_code.as_ref().map_or_else(
                    || Cow::Owned(program.host_program.get_binary()),
                    |code| Cow::Borrowed(code.as_slice()),
                );
                // The host files list the programs without gaps. Behind one that has no
                // binary, each program would get the code of the next one. They are left out
                // instead, and compiled from guest code next time.
                has_host_code &= !binary_code.is_empty();
                let host_code: &[u8] = if has_host_code { &binary_code } else { &[] };

                self.host_storage.add_shader_with_cb1(
                    program,
                    Some(stage_cb1.as_slice()),
                    host_code,
                    &self.capabilities,
                    Some(&mut streams),
                )?;

                packaged += 1;
                (self.state_change_callback)(ShaderCacheState::Packaging, packaged, count);
            }

            info!("Rebuilt {} shaders successfully.", count);
        }

        Ok(())
    }

    // -------------------------------------------------------------------
    // Async worker thread
    // -------------------------------------------------------------------

    /// Worker thread body: consumes guest code from the channel and recompiles.
    fn process_async_queue(
        rx: Arc<Mutex<Receiver<AsyncProgramTranslation>>>,
        cancelled: &AtomicBool,
        capabilities: &Capabilities,
        compilation_queue: &Mutex<Vec<ProgramCompilation>>,
        is_ampere: bool,
    ) {
        let compiled_count = Arc::new(AtomicI32::new(0));
        loop {
            let task = {
                let rx = rx.lock();
                rx.recv()
            };
            let Ok(task) = task else { break };
            if cancelled.load(Ordering::Relaxed) {
                break;
            }
            Self::recompile_from_guest_code(
                RecompileContext {
                    capabilities,
                    compilation_queue,
                    compiled_count: &compiled_count,
                    total_count: 0,
                    is_ampere,
                },
                &task.guest_shaders,
                &task.specialization_state,
                task.program_index,
                task.is_compute,
            );
        }
    }

    // -------------------------------------------------------------------
    // Guest code recompilation (can run on worker threads)
    // -------------------------------------------------------------------

    /// Recompiles a shader from guest code.
    fn recompile_from_guest_code(
        ctx: RecompileContext<'_>,
        guest_shaders: &[Option<GuestCodeAndCbData>],
        spec_state: &ShaderSpecializationState,
        program_index: usize,
        is_compute: bool,
    ) {
        let t0 = std::time::Instant::now();
        let result = if is_compute {
            Self::recompile_compute(
                ctx.capabilities,
                guest_shaders,
                spec_state,
                program_index,
                ctx.is_ampere,
            )
        } else {
            Self::recompile_graphics(
                ctx.capabilities,
                guest_shaders,
                spec_state,
                program_index,
                ctx.is_ampere,
            )
        };

        let elapsed_ms = t0.elapsed().as_millis();
        if elapsed_ms >= 2_000 {
            let total_bytes: usize = guest_shaders.iter().flatten().map(|s| s.code.len()).sum();
            warn!(
                "Slow disk-cache shader recompile: program_index={} compute={} bytes={} elapsed={}ms",
                program_index, is_compute, total_bytes, elapsed_ms
            );
        }

        match result {
            Ok(compilation) => {
                ctx.compilation_queue.lock().push(compilation);
            }
            Err(e) => {
                error!("Error translating guest shader: {e}");
            }
        }
    }

    /// Recompiles a graphics shader from guest code.
    fn recompile_graphics(
        capabilities: &Capabilities,
        guest_shaders: &[Option<GuestCodeAndCbData>],
        spec_state: &ShaderSpecializationState,
        program_index: usize,
        is_ampere: bool,
    ) -> Result<ProgramCompilation, Box<dyn std::error::Error + Send + Sync>> {
        let base_flags = if is_ampere {
            DEFAULT_FLAGS | TranslationFlags::AMPERE
        } else {
            DEFAULT_FLAGS
        };
        let new_spec_state = ShaderSpecializationState::new_graphics(
            &spec_state.graphics_state,
            spec_state.pipeline_state,
            spec_state.transform_feedback_descriptors.clone(),
        );
        let new_spec_state = Arc::new(Mutex::new(new_spec_state));
        let old_spec_state = Arc::new(spec_state.clone());
        let counts = ResourceCounts::default();

        let api = capabilities.api;
        let has_cached_gs = guest_shaders
            .get(4)
            .is_some_and(std::option::Option::is_some);

        // Decode stages in reverse order, chaining next stage.
        let mut translator_contexts: Vec<Option<TranslatorContext>> =
            (0..=SHADER_STAGES).map(|_| None).collect();
        let mut next_stage_ref: Option<usize> = None;
        let mut error_slots = Vec::new();

        for stage_index in (0..SHADER_STAGES).rev() {
            let shader_slot = stage_index + 1;
            if let Some(Some(shader)) = guest_shaders.get(shader_slot) {
                let gpu_accessor = DiskCacheGpuAccessor::new(
                    capabilities.clone(),
                    shader.code.to_vec(),
                    shader.cb1_data.clone(),
                    old_spec_state.clone(),
                    new_spec_state.clone(),
                    counts.clone(),
                    stage_index as i32,
                    has_cached_gs,
                );
                let error_slot = gpu_accessor.error_slot();
                error_slots.push(Arc::clone(&error_slot));

                let options = create_translation_options(api, base_flags);
                let mut current = translator::create_context(0, Box::new(gpu_accessor), options);
                if let Some(err) = error_slot.lock().take() {
                    return Err(Box::new(err));
                }

                if let Some(next_idx) = next_stage_ref {
                    if let Some(ref next) = translator_contexts[next_idx] {
                        current.set_next_stage(next);
                    }
                }

                // Handle vertex A (dual vertex).
                if stage_index == 0 {
                    if let Some(Some(guest_a)) = guest_shaders.first() {
                        let gpu_accessor_a = DiskCacheGpuAccessor::new(
                            capabilities.clone(),
                            guest_a.code.to_vec(),
                            guest_a.cb1_data.clone(),
                            old_spec_state.clone(),
                            new_spec_state.clone(),
                            counts.clone(),
                            0,
                            has_cached_gs,
                        );
                        let error_slot_a = gpu_accessor_a.error_slot();
                        error_slots.push(Arc::clone(&error_slot_a));
                        let options_a = create_translation_options(
                            api,
                            base_flags | TranslationFlags::VERTEX_A,
                        );
                        let ctx_a =
                            translator::create_context(0, Box::new(gpu_accessor_a), options_a);
                        if let Some(err) = error_slot_a.lock().take() {
                            return Err(Box::new(err));
                        }
                        translator_contexts[0] = Some(ctx_a);
                    }
                }

                next_stage_ref = Some(shader_slot);
                translator_contexts[shader_slot] = Some(current);
            }
        }

        let has_geometry_shader = translator_contexts[4].is_some();
        let vertex_has_store = translator_contexts[1].as_ref().is_some_and(
            ryujinx_graphics_shader::translation::translator_context::TranslatorContext::has_store,
        );
        let geometry_has_store = has_geometry_shader
            && translator_contexts[4]
                .as_ref()
                .is_some_and(ryujinx_graphics_shader::translation::translator_context::TranslatorContext::has_store);

        if should_convert_vertex_to_compute(
            capabilities,
            vertex_has_store,
            geometry_has_store,
            has_geometry_shader,
        ) {
            drop(translator_contexts);
            // Cannot cache vertex-to-compute conversions.
            return Ok(ProgramCompilation {
                translated_stages: Vec::new(),
                shaders: Vec::new(),
                stage_cb1: Vec::new(),
                specialization_state: Arc::try_unwrap(new_spec_state)
                    .expect("spec state still shared")
                    .into_inner(),
                program_index,
                is_compute: false,
            });
        }

        counts.initialize_reserved_counts(
            capabilities.supports_transform_feedback,
            spec_state.transform_feedback_descriptors.is_some(),
            false,
        );

        let mut shaders: Vec<Option<CachedShaderStage>> =
            (0..guest_shaders.len()).map(|_| None).collect();
        let mut stage_cb1: Vec<Option<Vec<u8>>> = vec![None; guest_shaders.len()];
        let mut translated_stages = Vec::new();

        for stage_index in 0..SHADER_STAGES {
            let shader_slot = stage_index + 1;
            if translator_contexts[shader_slot].is_some() {
                let guest = guest_shaders[shader_slot].as_ref().unwrap();

                if stage_index == 0 && translator_contexts[0].is_some() {
                    // Dual vertex translation.
                    let mut ctx_a = translator_contexts[0].take().unwrap();
                    let mut ctx_b = translator_contexts[shader_slot].take().unwrap();
                    let program = ctx_b.translate_dual(&mut ctx_a, false);

                    let guest_a = guest_shaders[0].as_ref().unwrap();
                    shaders[0] = Some(CachedShaderStage::new_shared(
                        None,
                        Some(Arc::clone(&guest_a.code)),
                        None,
                    ));
                    stage_cb1[0] = Some(guest_a.cb1_data.clone());
                    shaders[1] = Some(CachedShaderStage::new_shared(
                        Some(program.info.clone()),
                        Some(Arc::clone(&guest.code)),
                        None,
                    ));
                    stage_cb1[1] = Some(guest.cb1_data.clone());

                    translated_stages.push(program);
                } else {
                    let mut ctx = translator_contexts[shader_slot].take().unwrap();
                    let program = ctx.translate(false);

                    shaders[shader_slot] = Some(CachedShaderStage::new_shared(
                        Some(program.info.clone()),
                        Some(Arc::clone(&guest.code)),
                        None,
                    ));
                    stage_cb1[shader_slot] = Some(guest.cb1_data.clone());
                    translated_stages.push(program);
                }
            }
        }

        for slot in &error_slots {
            if let Some(err) = slot.lock().take() {
                return Err(Box::new(err));
            }
        }

        Ok(ProgramCompilation {
            translated_stages,
            shaders,
            stage_cb1,
            specialization_state: Arc::try_unwrap(new_spec_state)
                .expect("spec state still shared")
                .into_inner(),
            program_index,
            is_compute: false,
        })
    }

    /// Recompiles a compute shader from guest code.
    fn recompile_compute(
        capabilities: &Capabilities,
        guest_shaders: &[Option<GuestCodeAndCbData>],
        spec_state: &ShaderSpecializationState,
        program_index: usize,
        is_ampere: bool,
    ) -> Result<ProgramCompilation, Box<dyn std::error::Error + Send + Sync>> {
        let base_flags = if is_ampere {
            DEFAULT_FLAGS | TranslationFlags::AMPERE
        } else {
            DEFAULT_FLAGS
        };
        let shader = guest_shaders
            .first()
            .and_then(|s| s.as_ref())
            .ok_or("missing compute shader guest code")?;

        let counts = ResourceCounts::default();
        counts.initialize_reserved_counts(capabilities.supports_transform_feedback, false, false);
        let new_spec_state = ShaderSpecializationState::new_compute(&spec_state.compute_state);
        let new_spec_arc = Arc::new(Mutex::new(new_spec_state));
        let old_spec_arc = Arc::new(spec_state.clone());

        let gpu_accessor = DiskCacheGpuAccessor::new(
            capabilities.clone(),
            shader.code.to_vec(),
            shader.cb1_data.clone(),
            old_spec_arc,
            new_spec_arc.clone(),
            counts,
            0,
            false,
        );
        let error_slot = gpu_accessor.error_slot();

        let options =
            create_translation_options(capabilities.api, base_flags | TranslationFlags::COMPUTE);
        let mut translator_context = translator::create_context(0, Box::new(gpu_accessor), options);
        if let Some(err) = error_slot.lock().take() {
            return Err(Box::new(err));
        }
        let program = translator_context.translate(false);
        drop(translator_context);
        if let Some(err) = error_slot.lock().take() {
            return Err(Box::new(err));
        }

        let shaders = vec![Some(CachedShaderStage::new_shared(
            Some(program.info.clone()),
            Some(Arc::clone(&shader.code)),
            None,
        ))];

        Ok(ProgramCompilation {
            translated_stages: vec![program],
            shaders,
            stage_cb1: vec![Some(shader.cb1_data.clone())],
            specialization_state: Arc::try_unwrap(new_spec_arc)
                .expect("spec state still shared")
                .into_inner(),
            program_index,
            is_compute: true,
        })
    }
}

// ---------------------------------------------------------------------------
// Helper context for recompilation (avoids passing many params)
// ---------------------------------------------------------------------------

struct RecompileContext<'a> {
    capabilities: &'a Capabilities,
    compilation_queue: &'a Mutex<Vec<ProgramCompilation>>,
    #[allow(dead_code)]
    compiled_count: &'a AtomicI32,
    #[allow(dead_code)]
    total_count: i32,
    is_ampere: bool,
}

// ---------------------------------------------------------------------------
// Standalone helpers
// ---------------------------------------------------------------------------

/// Creates translation options for the given API and flags.
fn create_translation_options(api: TargetApi, flags: TranslationFlags) -> TranslationOptions {
    use ryujinx_graphics_shader::translation::target::{
        TargetApi as ShaderTargetApi, TargetLanguage as ShaderTransTargetLanguage,
    };

    let target_api = match api {
        TargetApi::OpenGl => ShaderTargetApi::OpenGl,
        TargetApi::Vulkan => ShaderTargetApi::Vulkan,
    };

    TranslationOptions {
        target_language: if api == TargetApi::Vulkan {
            ShaderTransTargetLanguage::Spirv
        } else {
            ShaderTransTargetLanguage::Glsl
        },
        target_api,
        flags,
    }
}

/// Converts translated `ShaderProgram` stages into `ShaderSource` for the renderer.
fn create_shader_sources(stages: &[ShaderProgram]) -> Vec<ShaderSource> {
    stages
        .iter()
        .map(|program| ShaderSource {
            code: program.code.clone(),
            binary_code: program.binary_code.clone(),
            // ShaderStage and TargetLanguage are now the same type in both crates.
            stage: program.info.stage,
            language: program.language,
        })
        .collect()
}

/// Builds a `ShaderInfo` from cached shader stages (for loading host binaries).
fn build_shader_info_from_stages(
    capabilities: &Capabilities,
    shaders: &[Option<CachedShaderStage>],
    spec_state: &ShaderSpecializationState,
    from_cache: bool,
) -> ShaderInfo {
    let tf_enabled = spec_state.transform_feedback_descriptors.is_some();
    let mut builder = ShaderInfoBuilder::new(capabilities.clone(), tf_enabled, false);

    for stage in shaders.iter().flatten() {
        if let Some(ref info) = stage.info {
            builder.add_stage_info(info, false);
        }
    }

    builder.build(spec_state.pipeline_state, from_cache)
}

/// Checks if vertex shaders should be converted to compute (for missing features).
const fn should_convert_vertex_to_compute(
    capabilities: &Capabilities,
    vertex_has_store: bool,
    geometry_has_store: bool,
    has_geometry_shader: bool,
) -> bool {
    if !capabilities.supports_vertex_store_and_atomics && vertex_has_store {
        return true;
    }

    has_geometry_shader && should_convert_geometry_to_compute(capabilities, geometry_has_store)
}

/// Checks if geometry shaders should be converted to compute.
const fn should_convert_geometry_to_compute(
    capabilities: &Capabilities,
    geometry_has_store: bool,
) -> bool {
    (!capabilities.supports_vertex_store_and_atomics && geometry_has_store)
        || !capabilities.supports_geometry_shader
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn default_flags_includes_debug() {
        assert!(DEFAULT_FLAGS.contains(TranslationFlags::DEBUG_MODE));
    }

    #[test]
    fn shader_stage_types_unified() {
        use ryujinx_graphics_gal::ShaderStage;
        // After consolidation, shader and GAL use the same ShaderStage type.
        let stages = [
            ShaderStage::Compute,
            ShaderStage::Vertex,
            ShaderStage::TessellationControl,
            ShaderStage::TessellationEvaluation,
            ShaderStage::Geometry,
            ShaderStage::Fragment,
        ];

        for stage in stages {
            // Verify they are the same type through shader's re-export.
            let shader_stage: ryujinx_graphics_shader::enums::ShaderStage = stage;
            assert_eq!(shader_stage, stage);
        }
    }

    #[test]
    fn should_convert_vertex_to_compute_behavior() {
        let mut caps = Capabilities::default();
        caps.supports_vertex_store_and_atomics = true;
        caps.supports_geometry_shader = true;

        // All supported -- no conversion.
        assert!(!should_convert_vertex_to_compute(&caps, true, true, true));
        assert!(!should_convert_vertex_to_compute(
            &caps, false, false, false
        ));

        // Vertex has store but not supported.
        caps.supports_vertex_store_and_atomics = false;
        assert!(should_convert_vertex_to_compute(&caps, true, false, false));

        // Geometry without support.
        caps.supports_vertex_store_and_atomics = true;
        caps.supports_geometry_shader = false;
        assert!(should_convert_vertex_to_compute(&caps, false, false, true));
    }

    #[test]
    fn should_convert_geometry_to_compute_behavior() {
        let mut caps = Capabilities::default();
        caps.supports_vertex_store_and_atomics = true;
        caps.supports_geometry_shader = true;

        assert!(!should_convert_geometry_to_compute(&caps, false));
        assert!(!should_convert_geometry_to_compute(&caps, true));

        caps.supports_geometry_shader = false;
        assert!(should_convert_geometry_to_compute(&caps, false));

        caps.supports_geometry_shader = true;
        caps.supports_vertex_store_and_atomics = false;
        assert!(should_convert_geometry_to_compute(&caps, true));
    }

    #[test]
    fn create_translation_options_vulkan() {
        let opts = create_translation_options(TargetApi::Vulkan, DEFAULT_FLAGS);
        assert_eq!(
            opts.target_language,
            ryujinx_graphics_shader::translation::target::TargetLanguage::Spirv
        );
    }

    #[test]
    fn create_translation_options_opengl() {
        let opts = create_translation_options(TargetApi::OpenGl, DEFAULT_FLAGS);
        assert_eq!(
            opts.target_language,
            ryujinx_graphics_shader::translation::target::TargetLanguage::Glsl
        );
    }

    #[test]
    fn cached_program_retains_concrete_host_program_type() {
        use crate::engine::test_utils::{MockProgram, MockRenderer};
        use crate::shader::GpuChannelComputeState;
        use ryujinx_graphics_gal::BackendRenderer;

        let renderer = MockRenderer;
        let info = ShaderInfoBuilder::new(Capabilities::default(), false, false).build(None, true);
        let prog = Arc::new(renderer.load_program_binary(&[], false, info));
        let spec = ShaderSpecializationState::new_compute(&GpuChannelComputeState::default());
        let cached =
            CachedShaderProgram::new(Arc::clone(&prog) as Arc<dyn Program>, spec, vec![None]);
        assert!(
            cached
                .host_program
                .as_any()
                .downcast_ref::<MockProgram>()
                .is_some(),
            "disk-cached program must hold the real concrete R::Program, not a dummy placeholder",
        );
    }

    /// Program that records the graphics pipelines it was pre-warmed for.
    struct PrewarmProgram {
        id: u32,
        log: Arc<Mutex<Vec<(u32, u32)>>>,
    }

    impl Program for PrewarmProgram {
        fn check_program_link(&self, _blocking: bool) -> ProgramLinkStatus {
            ProgramLinkStatus::Success
        }
        fn get_binary(&self) -> Vec<u8> {
            Vec::new()
        }
        fn prewarm_compute_pipeline(&self) {
            self.log.lock().push((self.id, 0));
        }
        fn prewarm_graphics_pipeline(&self, samples: u32) {
            self.log.lock().push((self.id, samples));
        }
        fn as_any(&self) -> &dyn core::any::Any {
            self
        }
    }

    /// Returns a program that logs its `id` and the sample count when it is pre-warmed,
    /// which is 0 for compute pipelines.
    fn cached_program(
        log: &Arc<Mutex<Vec<(u32, u32)>>>,
        id: u32,
        stages: usize,
        samples: Option<i32>,
        size: usize,
    ) -> LoadedProgram {
        use crate::shader::GpuChannelGraphicsState;

        let pipeline = samples.map(|samples_count| ryujinx_graphics_gal::ProgramPipelineState {
            samples_count,
            ..crate::engine::threed::state_updater::default_pipeline_state()
        });
        let spec = ShaderSpecializationState::new_graphics(
            &GpuChannelGraphicsState::default(),
            pipeline,
            None,
        );
        let host = Arc::new(PrewarmProgram {
            id,
            log: Arc::clone(log),
        });
        let shaders = (0..stages).map(|_| None).collect();
        (
            Arc::new(CachedShaderProgram::new(host, spec, shaders)),
            size,
            None,
            Vec::new(),
        )
    }

    /// Program that can tell its host binary, like those of the Vulkan backend.
    struct BinaryProgram(Vec<u8>);

    impl Program for BinaryProgram {
        fn check_program_link(&self, _blocking: bool) -> ProgramLinkStatus {
            ProgramLinkStatus::Success
        }
        fn get_binary(&self) -> Vec<u8> {
            self.0.clone()
        }
        fn as_any(&self) -> &dyn core::any::Any {
            self
        }
    }

    /// Returns a loader for the cache in `dir` that finished loading a compute program for
    /// each of the `(is_binary, binary)` pairs.
    fn loader_with_programs(
        dir: &std::path::Path,
        api: TargetApi,
        programs: &[(bool, &[u8])],
    ) -> ParallelDiskCacheLoader<crate::engine::test_utils::MockRenderer> {
        use crate::engine::test_utils::{MockProgram, MockRenderer};
        use crate::shader::GpuChannelComputeState;
        use ryujinx_graphics_shader::program::ShaderProgramInfo;

        let mut loader = ParallelDiskCacheLoader::new(
            Arc::new(Capabilities {
                api,
                vendor_name: "NVIDIA".to_owned(),
                ..Capabilities::default()
            }),
            Arc::new(MockRenderer),
            Arc::new(Mutex::new(ShaderCacheHashTable::new())),
            Arc::new(Mutex::new(ComputeShaderCacheHashTable::new())),
            DiskCacheHostStorage::new(Some(dir.to_path_buf())),
            Arc::new(|_, _, _| {}),
            Arc::new(AtomicBool::new(false)),
            false,
        );
        for (program_index, &(is_binary, binary)) in programs.iter().enumerate() {
            let stage = CachedShaderStage::new(
                Some(ShaderProgramInfo::default()),
                Some(vec![program_index as u8 + 1; 8]),
                None,
            );
            let cached_program = Arc::new(CachedShaderProgram::new(
                Arc::new(BinaryProgram(binary.to_vec())),
                ShaderSpecializationState::new_compute(&GpuChannelComputeState::default()),
                vec![Some(stage)],
            ));
            let entry = ProgramEntry {
                cached_program,
                host_program: Arc::new(MockProgram),
                binary_code: Some(binary.to_vec()),
                stage_cb1: vec![Some(vec![program_index as u8 + 0xA0; 4])],
                program_index,
                is_compute: true,
                is_binary,
            };
            loader.process_compiled_program(entry, ProgramLinkStatus::Success, false);
        }
        loader
    }

    /// Reads the host code of all programs back from the cache files of `loader`.
    fn stored_host_code(
        loader: &mut ParallelDiskCacheLoader<crate::engine::test_utils::MockRenderer>,
    ) -> Vec<Option<Vec<u8>>> {
        let (_, entries) = loader.host_storage.load_shared_entries().unwrap();
        let timestamp = loader.host_storage.get_shared_timestamp();
        let (mut toc, mut data) = (None, None);
        entries
            .iter()
            .map(|entry| {
                loader
                    .host_storage
                    .read_host_code(
                        &loader.capabilities,
                        &entry.guest_shaders,
                        entry.program_index,
                        timestamp,
                        &mut toc,
                        &mut data,
                    )
                    .unwrap()
                    .map(|host| host.host_code)
            })
            .collect()
    }

    #[test]
    fn binaries_are_dropped_once_the_host_cache_has_them() {
        type Loader = ParallelDiskCacheLoader<crate::engine::test_utils::MockRenderer>;

        let binaries: [&[u8]; 3] = [&[1; 8], &[2; 4], &[3; 12]];
        let programs = [
            (true, binaries[0]),
            (false, binaries[1]),
            (true, binaries[2]),
        ];
        let kept = |loader: &Loader| -> Vec<bool> {
            let programs = loader.program_list.values();
            programs.map(|(_, _, binary, _)| binary.is_some()).collect()
        };
        let sizes = |loader: &Loader| -> Vec<usize> {
            let entries = Loader::compute_prewarm_entries(loader.program_list.values());
            entries.into_iter().map(|(size, ..)| size).collect()
        };

        let dir = tempfile::tempdir().unwrap();
        let mut loader = loader_with_programs(dir.path(), TargetApi::Vulkan, &programs);
        assert!(loader.needs_host_regen);
        assert_eq!(kept(&loader), [false, true, false]);
        assert_eq!(sizes(&loader), [8, 4, 12]);

        // The files get all of them, wherever they come from.
        loader.rebuild_cache();
        let stored = stored_host_code(&mut loader);
        assert_eq!(stored, binaries.map(|binary| Some(binary.to_vec())));
        assert_eq!(kept(&loader), [false; 3]);
        assert_eq!(sizes(&loader), [8, 4, 12], "same pre-warm order");

        // OpenGL drivers do not have to return the binary that a program was loaded from.
        let dir = tempfile::tempdir().unwrap();
        let loader = loader_with_programs(dir.path(), TargetApi::OpenGl, &programs);
        assert_eq!(kept(&loader), [true; 3]);
        assert_eq!(sizes(&loader), [8, 4, 12]);
    }

    #[test]
    fn programs_never_get_the_host_code_of_another_one() {
        let dir = tempfile::tempdir().unwrap();
        let programs: [(bool, &[u8]); 3] = [(true, &[1; 8]), (true, &[]), (false, &[3; 12])];
        let mut loader = loader_with_programs(dir.path(), TargetApi::Vulkan, &programs);
        loader.rebuild_cache();
        assert_eq!(
            stored_host_code(&mut loader),
            [Some(vec![1; 8]), None, None]
        );
    }

    #[test]
    fn graphics_programs_are_prewarmed_smallest_first_for_their_samples() {
        type Loader = ParallelDiskCacheLoader<crate::engine::test_utils::MockRenderer>;

        let log = Arc::new(Mutex::new(Vec::new()));
        let programs = [
            cached_program(&log, 1, SHADER_STAGES + 1, Some(4), 300),
            cached_program(&log, 2, 1, None, 10),
            cached_program(&log, 3, SHADER_STAGES + 1, None, 100),
            cached_program(&log, 4, SHADER_STAGES + 1, Some(0), 200),
        ];

        assert_eq!(Loader::compute_prewarm_entries(programs.iter()).len(), 1);
        let queue = PrewarmQueue::new(Loader::graphics_prewarm_entries(programs.iter()));
        assert_eq!(queue.remaining(), 3);
        while let Some((program, samples)) = queue.take_next() {
            program.prewarm_graphics_pipeline(samples);
        }
        assert_eq!(queue.remaining(), 0);
        assert_eq!(*log.lock(), [(3, 1), (4, 1), (1, 4)]);
    }

    #[test]
    fn leftover_programs_are_handed_off_in_first_use_order() {
        type Loader = ParallelDiskCacheLoader<crate::engine::test_utils::MockRenderer>;

        // Programs 0..8 in the order of the disk cache, with a compute program in
        // between that is no part of the graphics queue.
        let log = Arc::new(Mutex::new(Vec::new()));
        let sizes = [700, 100, 600, 0, 500, 200, 400, 300];
        let programs: Vec<_> = (0u32..)
            .zip(sizes)
            .map(|(id, size)| {
                let stages = if id == 3 { 1 } else { SHADER_STAGES + 1 };
                cached_program(&log, id, stages, Some(1), size)
            })
            .collect();
        let queue = PrewarmQueue::new(Loader::graphics_prewarm_entries(programs.iter()));
        let run = |queue: &PrewarmQueue, count: usize| {
            for _ in 0..count {
                let (program, samples) = queue.take_next().expect("not empty");
                program.prewarm_graphics_pipeline(samples);
            }
            let ids: Vec<u32> = log.lock().drain(..).map(|(id, _)| id).collect();
            ids
        };

        assert_eq!(run(&queue, 3), [1, 5, 7], "smallest first while loading");
        let leftovers = queue.leftovers();
        assert_eq!(leftovers.remaining(), 4);
        assert_eq!(
            run(&leftovers, 4),
            [0, 2, 4, 6],
            "first used first afterwards"
        );
        assert!(leftovers.take_next().is_none());

        // The threads try to take one more each once a queue is empty.
        assert_eq!(run(&queue, 4), [6, 4, 2, 0]);
        assert!(queue.take_next().is_none());
        assert!(queue.take_next().is_none());
        assert_eq!(queue.leftovers().remaining(), 0);
    }

    #[test]
    fn leftover_compute_and_graphics_programs_take_turns() {
        type Loader = ParallelDiskCacheLoader<crate::engine::test_utils::MockRenderer>;

        // Compute programs count from 0 and graphics programs from 1000.
        let log = Arc::new(Mutex::new(Vec::new()));
        let leftovers = |compute: u32, graphics: u32| {
            let compute = (0..compute).map(|id| cached_program(&log, id, 1, None, 1));
            let graphics = (1000..1000 + graphics)
                .map(|id| cached_program(&log, id, SHADER_STAGES + 1, Some(4), 1));
            let programs: Vec<_> = compute.chain(graphics).collect();
            let queue = |entries: Vec<_>| {
                (!entries.is_empty()).then(|| Arc::new(PrewarmQueue::new(entries)))
            };
            PrewarmLeftovers {
                compute: queue(Loader::compute_prewarm_entries(programs.iter())),
                graphics: queue(Loader::graphics_prewarm_entries(programs.iter())),
            }
        };
        let compute = |ids: std::ops::Range<u32>| ids.map(|id| (id, 0));
        let graphics = |ids: std::ops::Range<u32>| ids.map(|id| (1000 + id, 4));

        let cancel = AtomicBool::new(false);
        let both = leftovers(40, 20);
        assert_eq!(both.remaining(), (40, 20));
        both.enqueue(&cancel);
        assert_eq!(both.remaining(), (0, 0));
        let expected: Vec<_> = compute(0..16)
            .chain(graphics(0..16))
            .chain(compute(16..32))
            .chain(graphics(16..20))
            .chain(compute(32..40))
            .collect();
        assert_eq!(*log.lock(), expected);

        // Either kind may be missing.
        for (kinds, expected) in [
            ((20, 0), compute(0..20).collect::<Vec<_>>()),
            ((0, 20), graphics(0..20).collect()),
            ((0, 0), Vec::new()),
        ] {
            log.lock().clear();
            leftovers(kinds.0, kinds.1).enqueue(&cancel);
            assert_eq!(*log.lock(), expected);
        }

        log.lock().clear();
        cancel.store(true, Ordering::Release);
        let canceled = leftovers(20, 20);
        canceled.enqueue(&cancel);
        assert_eq!(canceled.remaining(), (20, 20));
        assert!(log.lock().is_empty());
    }

    #[test]
    fn leftovers_stop_right_after_the_program_during_which_they_were_canceled() {
        /// Program that sets the flag when it is pre-warmed.
        struct CancelingProgram(Arc<AtomicBool>);

        impl Program for CancelingProgram {
            fn check_program_link(&self, _blocking: bool) -> ProgramLinkStatus {
                ProgramLinkStatus::Success
            }
            fn get_binary(&self) -> Vec<u8> {
                Vec::new()
            }
            fn prewarm_compute_pipeline(&self) {
                self.0.store(true, Ordering::Release);
            }
            fn as_any(&self) -> &dyn core::any::Any {
                self
            }
        }

        let cancel = Arc::new(AtomicBool::new(false));
        let queue = || {
            let program = || Arc::new(CancelingProgram(Arc::clone(&cancel))) as Arc<dyn Program>;
            let entries = (0..20).map(|size| (size, 1, program())).collect();
            Some(Arc::new(PrewarmQueue::new(entries)))
        };
        let leftovers = PrewarmLeftovers {
            compute: queue(),
            graphics: queue(),
        };
        leftovers.enqueue(&cancel);
        assert_eq!(leftovers.remaining(), (19, 20));
    }

    #[test]
    fn prewarm_leaves_nothing_behind_within_its_budget() {
        use crate::engine::test_utils::MockRenderer;

        let mut loader = ParallelDiskCacheLoader::new(
            Arc::new(Capabilities::default()),
            Arc::new(MockRenderer),
            Arc::new(Mutex::new(ShaderCacheHashTable::new())),
            Arc::new(Mutex::new(ComputeShaderCacheHashTable::new())),
            DiskCacheHostStorage::new(None),
            Arc::new(|_, _, _| {}),
            Arc::new(AtomicBool::new(false)),
            false,
        );
        let log = Arc::new(Mutex::new(Vec::new()));
        for id in 0..40 {
            let entry = cached_program(&log, id, SHADER_STAGES + 1, Some(1), id as usize);
            loader.program_list.insert(id as usize, entry);
        }
        let entries = ParallelDiskCacheLoader::<MockRenderer>::graphics_prewarm_entries(
            loader.program_list.values(),
        );
        let compile: fn(&dyn Program, u32) = |p, samples| p.prewarm_graphics_pipeline(samples);
        assert!(
            loader
                .prewarm("graphics", entries.clone(), compile)
                .is_none()
        );
        assert_eq!(log.lock().len(), 40);

        // Nothing is started or handed over once loading is canceled.
        loader.cancelled.store(true, Ordering::Relaxed);
        assert!(loader.prewarm("graphics", entries, compile).is_none());
        assert_eq!(log.lock().len(), 40);
    }

    #[test]
    fn loaded_programs_share_guest_code_arc_and_strip_cb1_while_rebuild_preserves_it() {
        use crate::engine::test_utils::MockRenderer;
        use crate::shader::GpuChannelComputeState;
        use ryujinx_graphics_shader::program::ShaderProgramInfo;

        let dir = tempfile::tempdir().unwrap();
        let caps = Arc::new(Capabilities {
            api: TargetApi::Vulkan,
            vendor_name: "NVIDIA".to_owned(),
            ..Capabilities::default()
        });
        let compute_cache = Arc::new(Mutex::new(ComputeShaderCacheHashTable::new()));
        let mut loader = ParallelDiskCacheLoader::new(
            Arc::clone(&caps),
            Arc::new(MockRenderer),
            Arc::new(Mutex::new(ShaderCacheHashTable::new())),
            Arc::clone(&compute_cache),
            DiskCacheHostStorage::new(Some(dir.path().to_path_buf())),
            Arc::new(|_, _, _| {}),
            Arc::new(AtomicBool::new(false)),
            false,
        );

        let shared_code: Arc<[u8]> = Arc::from([0x11u8, 0x22, 0x33, 0x44, 0x55, 0x66, 0x77, 0x88]);
        let cb1_bytes = vec![0xCA, 0xFE, 0xBA, 0xBE];
        let guest_shaders = vec![Some(GuestCodeAndCbData::new(
            Arc::clone(&shared_code),
            cb1_bytes.clone(),
        ))];
        let host_entry = super::super::HostCacheEntry {
            host_code: vec![1, 2, 3, 4],
            shaders: vec![Some(CachedShaderStage::new_shared(
                Some(ShaderProgramInfo::default()),
                Some(Arc::clone(&shared_code)),
                Some(cb1_bytes.clone()),
            ))],
        };
        loader.queue_host_program(
            host_entry,
            &guest_shaders,
            ShaderSpecializationState::new_compute(&GpuChannelComputeState::default()),
            0,
            true,
        );
        loader.check_compilation_blocking();

        let cached_programs = compute_cache.lock().get_programs().to_vec();
        assert_eq!(cached_programs.len(), 1);
        let stage = cached_programs[0].shaders[0].as_ref().unwrap();
        assert!(
            stage.cb1_data.is_none(),
            "long-lived cached program stage must drop dead cb1_data"
        );
        assert!(
            Arc::ptr_eq(stage.code.as_ref().unwrap(), &shared_code),
            "cached stage must share guest code Arc<[u8]>"
        );

        // Rebuild must still serialize the transient `stage_cb1` to disk, then drop it.
        loader.rebuild_cache();
        assert!(
            loader.program_list[&0].3.is_empty(),
            "transient stage_cb1 must be cleared after rebuild_cache"
        );
        let (_, reloaded) = loader.host_storage.load_shared_entries().unwrap();
        assert_eq!(reloaded.len(), 1);
        assert_eq!(
            reloaded[0].guest_shaders[0].as_ref().unwrap().cb1_data,
            cb1_bytes
        );
    }

    #[test]
    fn low_core_prewarm_worker_threads_and_vram_cutoff_thresholds() {
        // <= 6 logical cores clamp to (threads / 2).clamp(1, 3).
        assert_eq!(prewarm_worker_threads(1, 100), 1);
        assert_eq!(prewarm_worker_threads(2, 100), 1);
        assert_eq!(prewarm_worker_threads(3, 100), 1);
        assert_eq!(prewarm_worker_threads(4, 100), 2);
        assert_eq!(prewarm_worker_threads(6, 100), 3);
        assert_eq!(prewarm_worker_threads(6, 2), 2);
        // > 6 logical cores keep the (threads / 2).clamp(2, 8) ceiling.
        assert_eq!(prewarm_worker_threads(8, 100), 4);
        assert_eq!(prewarm_worker_threads(12, 100), 6);
        assert_eq!(prewarm_worker_threads(16, 100), 8);
        assert_eq!(prewarm_worker_threads(32, 100), 8);

        // Early VRAM stop applies only to small GPUs (budget <= 4608 MiB) at >= 75%.
        assert!(!should_stop_prewarm_for_vram(0, 0));
        assert!(!should_stop_prewarm_for_vram(3071, 4096));
        assert!(should_stop_prewarm_for_vram(3072, 4096));
        assert!(!should_stop_prewarm_for_vram(3455, 4608));
        assert!(should_stop_prewarm_for_vram(3456, 4608));
        assert!(!should_stop_prewarm_for_vram(3457, 4609));
        assert!(!should_stop_prewarm_for_vram(7000, 8192));
    }

    #[test]
    fn prewarm_breaks_early_when_small_vram_reaches_75_percent() {
        use crate::engine::test_utils::MockRenderer;
        use std::sync::atomic::AtomicU64;

        struct VramMockRenderer {
            inner: MockRenderer,
            used_mib: Arc<AtomicU64>,
            budget_mib: u64,
        }

        impl ryujinx_graphics_gal::BackendRenderer for VramMockRenderer {
            type Pipeline = <MockRenderer as ryujinx_graphics_gal::BackendRenderer>::Pipeline;
            type Window = <MockRenderer as ryujinx_graphics_gal::BackendRenderer>::Window;
            type Texture = <MockRenderer as ryujinx_graphics_gal::BackendRenderer>::Texture;
            type Program = <MockRenderer as ryujinx_graphics_gal::BackendRenderer>::Program;
            type Sampler = <MockRenderer as ryujinx_graphics_gal::BackendRenderer>::Sampler;
            type CounterEvent =
                <MockRenderer as ryujinx_graphics_gal::BackendRenderer>::CounterEvent;
            type ImageArray = <MockRenderer as ryujinx_graphics_gal::BackendRenderer>::ImageArray;
            type TextureArray =
                <MockRenderer as ryujinx_graphics_gal::BackendRenderer>::TextureArray;
            type InterruptAction =
                <MockRenderer as ryujinx_graphics_gal::BackendRenderer>::InterruptAction;

            fn prefer_threading(&self) -> bool {
                self.inner.prefer_threading()
            }
            fn pipeline(&self) -> &Self::Pipeline {
                self.inner.pipeline()
            }
            fn window(&self) -> &Self::Window {
                self.inner.window()
            }
            fn program_count(&self) -> u32 {
                self.inner.program_count()
            }
            fn initialize(&mut self, log_level: ryujinx_graphics_gal::GraphicsDebugLevel) {
                self.inner.initialize(log_level);
            }
            fn background_context_action(
                &self,
                action: Box<dyn FnOnce() + Send>,
                always_background: bool,
            ) {
                self.inner
                    .background_context_action(action, always_background);
            }
            fn create_buffer(
                &self,
                size: i32,
                access: ryujinx_graphics_gal::BufferAccess,
            ) -> ryujinx_graphics_gal::BufferHandle {
                self.inner.create_buffer(size, access)
            }
            fn create_buffer_from_host(
                &self,
                pointer: *const u8,
                size: i32,
            ) -> ryujinx_graphics_gal::BufferHandle {
                self.inner.create_buffer_from_host(pointer, size)
            }
            fn create_buffer_sparse(
                &self,
                storage_buffers: &[ryujinx_graphics_gal::BufferRange],
            ) -> ryujinx_graphics_gal::BufferHandle {
                self.inner.create_buffer_sparse(storage_buffers)
            }
            fn create_image_array(&self, size: i32, is_buffer: bool) -> Self::ImageArray {
                self.inner.create_image_array(size, is_buffer)
            }
            fn create_program(&self, shaders: &[ShaderSource], info: ShaderInfo) -> Self::Program {
                self.inner.create_program(shaders, info)
            }
            fn create_sampler(
                &self,
                info: ryujinx_graphics_gal::SamplerCreateInfo,
            ) -> Self::Sampler {
                self.inner.create_sampler(info)
            }
            fn create_texture(
                &self,
                info: ryujinx_graphics_gal::TextureCreateInfo,
            ) -> Self::Texture {
                self.inner.create_texture(info)
            }
            fn create_texture_array(&self, size: i32, is_buffer: bool) -> Self::TextureArray {
                self.inner.create_texture_array(size, is_buffer)
            }
            fn prepare_host_mapping(&self, address: usize, size: u64) -> bool {
                self.inner.prepare_host_mapping(address, size)
            }
            fn create_sync(&self, id: u64, strict: bool) {
                self.inner.create_sync(id, strict);
            }
            fn delete_buffer(&self, buffer: ryujinx_graphics_gal::BufferHandle) {
                self.inner.delete_buffer(buffer);
            }
            fn get_buffer_data(
                &self,
                buffer: ryujinx_graphics_gal::BufferHandle,
                offset: i32,
                size: i32,
            ) -> Vec<u8> {
                self.inner.get_buffer_data(buffer, offset, size)
            }
            fn get_capabilities(&self) -> Capabilities {
                self.inner.get_capabilities()
            }
            fn get_current_sync(&self) -> u64 {
                self.inner.get_current_sync()
            }
            fn get_hardware_info(&self) -> ryujinx_graphics_gal::HardwareInfo {
                self.inner.get_hardware_info()
            }
            fn load_program_binary(
                &self,
                program_binary: &[u8],
                has_fragment_shader: bool,
                info: ShaderInfo,
            ) -> Self::Program {
                self.inner
                    .load_program_binary(program_binary, has_fragment_shader, info)
            }
            fn set_buffer_data(
                &self,
                buffer: ryujinx_graphics_gal::BufferHandle,
                offset: i32,
                data: &[u8],
            ) {
                self.inner.set_buffer_data(buffer, offset, data);
            }
            fn update_counters(&self) {
                self.inner.update_counters();
            }
            fn pre_frame(&self) {
                self.inner.pre_frame();
            }
            fn report_counter(
                &self,
                counter_type: ryujinx_graphics_gal::CounterType,
                divisor: f32,
                host_reserved: bool,
            ) -> Self::CounterEvent {
                self.inner
                    .report_counter(counter_type, divisor, host_reserved)
            }
            fn reset_counter(&self, counter_type: ryujinx_graphics_gal::CounterType) {
                self.inner.reset_counter(counter_type);
            }
            fn wait_sync(&self, id: u64) {
                self.inner.wait_sync(id);
            }
            fn set_interrupt_action(&self, action: Box<Self::InterruptAction>) {
                self.inner.set_interrupt_action(action);
            }
            fn screenshot(&self) -> Option<ryujinx_graphics_gal::ScreenCaptureImageInfo> {
                self.inner.screenshot()
            }
            fn vram_usage_mib(&self) -> (u64, u64) {
                (self.used_mib.load(Ordering::Relaxed), self.budget_mib)
            }
        }

        struct PressureProgram {
            used_mib: Arc<AtomicU64>,
            compiled: Arc<AtomicUsize>,
        }

        impl Program for PressureProgram {
            fn check_program_link(&self, _blocking: bool) -> ProgramLinkStatus {
                ProgramLinkStatus::Success
            }
            fn get_binary(&self) -> Vec<u8> {
                Vec::new()
            }
            fn prewarm_compute_pipeline(&self) {
                let n = self.compiled.fetch_add(1, Ordering::Relaxed) + 1;
                if n >= 16 {
                    // Cross 75% of 4096 MiB (3072 MiB) well before the 128th shader.
                    self.used_mib.store(3200, Ordering::Relaxed);
                }
            }
            fn as_any(&self) -> &dyn core::any::Any {
                self
            }
        }

        let used_mib = Arc::new(AtomicU64::new(1500));
        let compiled = Arc::new(AtomicUsize::new(0));
        let renderer = Arc::new(VramMockRenderer {
            inner: MockRenderer,
            used_mib: Arc::clone(&used_mib),
            budget_mib: 4096,
        });
        let loader = ParallelDiskCacheLoader::new(
            Arc::new(Capabilities::default()),
            renderer,
            Arc::new(Mutex::new(ShaderCacheHashTable::new())),
            Arc::new(Mutex::new(ComputeShaderCacheHashTable::new())),
            DiskCacheHostStorage::new(None),
            Arc::new(|_, _, _| {}),
            Arc::new(AtomicBool::new(false)),
            false,
        );
        let entries: Vec<(usize, u32, Arc<dyn Program>)> = (0..128)
            .map(|i| {
                let p: Arc<dyn Program> = Arc::new(PressureProgram {
                    used_mib: Arc::clone(&used_mib),
                    compiled: Arc::clone(&compiled),
                });
                (i, 1, p)
            })
            .collect();
        let compile: fn(&dyn Program, u32) = |p, _| p.prewarm_compute_pipeline();

        let remaining = loader.prewarm("compute", entries.clone(), compile);
        let done = compiled.load(Ordering::Relaxed);
        assert!(
            remaining.is_some(),
            "prewarm must return remaining queue when breaking early on VRAM pressure"
        );
        assert!(
            (32..128).contains(&done),
            "expected early stop shortly after the 32-shader check boundary, got {done}/128"
        );

        // Once VRAM is already >= 75%, subsequent prewarm stops immediately at 0.
        let before = compiled.load(Ordering::Relaxed);
        let skipped = loader.prewarm("graphics", entries, compile);
        assert_eq!(skipped.map(|q| q.remaining()), Some(128));
        assert_eq!(compiled.load(Ordering::Relaxed), before);
    }

    #[test]
    fn translation_thread_count_is_bounded_and_cancel_token_stops_loader() {
        use crate::engine::test_utils::MockRenderer;

        let threads = translation_thread_count();
        assert!((1..=8).contains(&threads));

        let cancel = Arc::new(AtomicBool::new(false));
        let loader = ParallelDiskCacheLoader::new(
            Arc::new(Capabilities::default()),
            Arc::new(MockRenderer),
            Arc::new(Mutex::new(ShaderCacheHashTable::new())),
            Arc::new(Mutex::new(ComputeShaderCacheHashTable::new())),
            DiskCacheHostStorage::new(None),
            Arc::new(|_, _, _| {}),
            Arc::clone(&cancel),
            false,
        );
        assert!(loader.active());
        cancel.store(true, Ordering::Release);
        assert!(!loader.active());
    }
}
