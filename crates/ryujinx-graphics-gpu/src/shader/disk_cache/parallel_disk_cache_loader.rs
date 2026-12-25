// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! Parallel shader cache loader.
//!
//! Loads and recompiles shaders from the disk cache using multiple threads.
//! Host binary programs are validated in the main thread while guest code is
//! translated in parallel on worker threads.

use std::collections::BTreeMap;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicI32, Ordering};
use std::sync::mpsc::{self, Receiver, SyncSender};
use std::thread;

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
use crate::shader::{
    CachedShaderProgram, CachedShaderStage, ComputeShaderCacheHashTable, ResourceCounts,
    ShaderCacheHashTable, ShaderCacheState, ShaderInfoBuilder, ShaderSpecializationState,
};

use super::{pack_shader_binaries, unpack_shader_binaries};

/// Number of worker threads for async guest shader translation.
const THREAD_COUNT: usize = 8;

/// Default translation flags used for all shader compilations (must match
/// `shader_cache::DEFAULT_FLAGS`).
const DEFAULT_FLAGS: TranslationFlags = TranslationFlags::DEBUG_MODE;

/// Constants for shader stages.
const SHADER_STAGES: usize = 5;

// ---------------------------------------------------------------------------
// Internal types
// ---------------------------------------------------------------------------

/// Program entry in the validation queue.
struct ProgramEntry<R: Renderer> {
    /// Cached shader program.
    cached_program: Arc<CachedShaderProgram>,
    /// Host program object being compiled (shared with `cached_program.host_program`).
    host_program: Arc<R::Program>,
    /// Optional binary code (SPIR-V). If present, used instead of backend binary.
    binary_code: Option<Vec<u8>>,
    /// Program index in the cache.
    program_index: usize,
    /// Whether this is a compute shader.
    is_compute: bool,
    /// Whether this is from a host binary (vs. recompiled from guest).
    is_binary: bool,
}

/// Translated shader waiting for host compilation.
struct ProgramCompilation {
    /// Translated shader stages.
    translated_stages: Vec<ShaderProgram>,
    /// Cached shader stages for the program.
    shaders: Vec<Option<CachedShaderStage>>,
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
    program_list: BTreeMap<usize, (Arc<CachedShaderProgram>, Vec<u8>)>,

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
        let threads = std::thread::available_parallelism().map_or(4, |n| n.get().min(8));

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
    /// Returns any remaining un-prewarmed compute programs `(programs, next_idx)`
    /// if the 4-second synchronous startup prewarm budget elapsed before all
    /// cached compute shaders were compiled.
    pub fn load_shaders(
        &mut self,
    ) -> Option<(
        Arc<Vec<Arc<dyn Program>>>,
        Arc<std::sync::atomic::AtomicUsize>,
    )> {
        let (tx, rx) = mpsc::sync_channel::<AsyncProgramTranslation>(THREAD_COUNT);
        self.async_translation_sender = Some(tx);
        let rx = Arc::new(Mutex::new(rx));

        let program_count = self.host_storage.get_program_count() as i32;
        if program_count == 0 {
            (self.state_change_callback)(ShaderCacheState::Loaded, 0, 0);
            return None;
        }
        self.compiled_count.store(0, Ordering::Relaxed);
        self.total_count = program_count;

        (self.state_change_callback)(ShaderCacheState::Start, 0, program_count);
        info!("Loading {} shaders from the cache...", program_count);

        // Spawn worker threads.
        let mut workers = Vec::with_capacity(THREAD_COUNT);
        let is_ampere = self.is_ampere;
        for index in 0..THREAD_COUNT {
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

        // Pre-warm cached non-HMMA compute `VkPipeline`s in parallel across
        // worker threads (sorted smallest SPIR-V first) before gameplay begins.
        // Already-cached binaries in `vulkan_pso.bin` hit in <0.5ms each even
        // for >64 KiB shaders, while the 4s deadline keeps cold startup snappy
        // and hands any remaining heavy compute shaders to background threads.
        let mut remaining_prewarm: Option<(
            Arc<Vec<Arc<dyn Program>>>,
            Arc<std::sync::atomic::AtomicUsize>,
        )> = None;
        if self.active() && self.capabilities.api == TargetApi::Vulkan {
            let mut compute_entries: Vec<(usize, Arc<dyn Program>)> = self
                .program_list
                .values()
                .filter(|(prog, _)| prog.shaders.len() == 1 && !prog.uses_hmma)
                .map(|(prog, host_bin)| (host_bin.len(), Arc::clone(&prog.host_program)))
                .collect();
            compute_entries.sort_unstable_by_key(|(len, _)| *len);
            let compute_programs: Vec<Arc<dyn Program>> =
                compute_entries.into_iter().map(|(_, p)| p).collect();
            if !compute_programs.is_empty() {
                let prewarm_t0 = std::time::Instant::now();
                let total_comp = compute_programs.len();
                let next_idx = Arc::new(std::sync::atomic::AtomicUsize::new(0));
                let progs = Arc::new(compute_programs);
                let num_threads = std::thread::available_parallelism()
                    .map_or(4, |n| (n.get() / 2).clamp(2, 8))
                    .min(total_comp);
                let deadline = prewarm_t0 + std::time::Duration::from_secs(4);
                let warmed = Arc::new(std::sync::atomic::AtomicUsize::new(0));
                let mut prewarm_workers = Vec::with_capacity(num_threads);
                for w in 0..num_threads {
                    let progs = Arc::clone(&progs);
                    let next_idx = Arc::clone(&next_idx);
                    let cancelled = Arc::clone(&self.cancelled);
                    let warmed = Arc::clone(&warmed);
                    if let Ok(h) = thread::Builder::new()
                        .name(format!("GPU.CompPrewarm.{w}"))
                        .stack_size(8 * 1024 * 1024)
                        .spawn(move || {
                            while !cancelled.load(Ordering::Relaxed)
                                && std::time::Instant::now() < deadline
                            {
                                let i = next_idx.fetch_add(1, Ordering::Relaxed);
                                if i >= progs.len() {
                                    break;
                                }
                                progs[i].prewarm_compute_pipeline();
                                warmed.fetch_add(1, Ordering::Relaxed);
                            }
                        })
                    {
                        prewarm_workers.push(h);
                    }
                }
                for h in prewarm_workers {
                    let _ = h.join();
                }
                let warmed_count = warmed.load(Ordering::Relaxed);
                self.renderer.flush_caches();
                info!(
                    "Pre-warmed {}/{} compute pipelines across {} threads in {:.1}ms.",
                    warmed_count,
                    total_comp,
                    num_threads,
                    prewarm_t0.elapsed().as_secs_f64() * 1000.0
                );
                if self.active() && next_idx.load(Ordering::Relaxed) < total_comp {
                    remaining_prewarm = Some((progs, next_idx));
                }
            }
        }

        info!("Shader cache loaded.");
        (self.state_change_callback)(ShaderCacheState::Loaded, program_count, program_count);
        remaining_prewarm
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
        // Build CachedShaderStage array from host entry.
        let shaders: Vec<Option<CachedShaderStage>> = host_entry
            .shaders
            .into_iter()
            .enumerate()
            .map(|(i, stage_opt)| {
                if let Some(stage) = stage_opt {
                    Some(stage)
                } else if let Some(Some(guest)) = guest_shaders.get(i) {
                    // Keep guest code for potential recompilation.
                    Some(CachedShaderStage::new(
                        None,
                        Some(guest.code.clone()),
                        Some(guest.cb1_data.clone()),
                    ))
                } else {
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

            self.program_list
                .insert(entry.program_index, (entry.cached_program, binary_code));
            self.signal_compiled();
        } else if entry.is_binary {
            // Host binary failed -- try recompiling from guest code.
            let program = entry.cached_program;

            let guest_shaders: Vec<Option<GuestCodeAndCbData>> = program
                .shaders
                .iter()
                .map(|s| {
                    s.as_ref().map(|shader| {
                        GuestCodeAndCbData::new(
                            shader.code.clone().unwrap_or_default(),
                            shader.cb1_data.clone().unwrap_or_default(),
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
    fn rebuild_cache(&mut self) {
        let result = self.rebuild_cache_inner();
        if let Err(e) = result {
            warn!("Error rebuilding shader cache: {e}");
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

            for (program, binary_code) in self.program_list.values() {
                if !self.active() {
                    break;
                }

                self.host_storage.add_shader(
                    program,
                    binary_code,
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
                    shader.code.clone(),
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
                            guest_a.code.clone(),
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
                    shaders[0] = Some(CachedShaderStage::new(
                        None,
                        Some(guest_a.code.clone()),
                        Some(guest_a.cb1_data.clone()),
                    ));
                    shaders[1] = Some(CachedShaderStage::new(
                        Some(program.info.clone()),
                        Some(guest.code.clone()),
                        Some(guest.cb1_data.clone()),
                    ));

                    translated_stages.push(program);
                } else {
                    let mut ctx = translator_contexts[shader_slot].take().unwrap();
                    let program = ctx.translate(false);

                    shaders[shader_slot] = Some(CachedShaderStage::new(
                        Some(program.info.clone()),
                        Some(guest.code.clone()),
                        Some(guest.cb1_data.clone()),
                    ));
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
            shader.code.clone(),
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

        let shaders = vec![Some(CachedShaderStage::new(
            Some(program.info.clone()),
            Some(shader.code.clone()),
            Some(shader.cb1_data.clone()),
        ))];

        Ok(ProgramCompilation {
            translated_stages: vec![program],
            shaders,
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
}
