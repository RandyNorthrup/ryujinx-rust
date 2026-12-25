// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! Runtime shader cache.
//!
//! Manages the compilation, caching and retrieval of GPU shader programs.
//! Serves as the central orchestrator that ties together:
//! - [`ShaderCacheHashTable`] and [`ComputeShaderCacheHashTable`] for in-memory lookup
//! - [`DiskCacheHostStorage`] and [`BackgroundDiskCacheWriter`] for on-disk persistence
//! - [`ParallelDiskCacheLoader`] for loading cached shaders at startup
//! - Shader translation via [`TranslatorContext`]
//!
//! Ported from `Ryujinx.Graphics.Gpu/Shader/ShaderCache.cs`.

use std::collections::{HashMap, VecDeque};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Duration;

use parking_lot::{Condvar, Mutex};

use tracing::warn;

use ryujinx_graphics_gal::{
    Capabilities, Program, ProgramLinkStatus, ProgramPipelineState, Renderer, ShaderSource,
    ShaderStage, TargetApi, TargetLanguage,
};
use ryujinx_graphics_shader::enums;
use ryujinx_graphics_shader::gpu_accessor::GpuAccessor as GpuAccessorTrait;
use ryujinx_graphics_shader::program::ShaderProgram;
use ryujinx_graphics_shader::translation::target::TranslationFlags;
use ryujinx_graphics_shader::translation::translation_options::TranslationOptions;
use ryujinx_graphics_shader::translation::translator;
use ryujinx_graphics_shader::translation::translator_context::TranslatorContext;

use crate::gpu_context::GpuContext;
use crate::memory::memory_manager::PTE_UNMAPPED;
use crate::memory::{BufferManager, MemoryManager};
use crate::shader::disk_cache::{
    BackgroundDiskCacheWriter, DiskCacheHostStorage, ParallelDiskCacheLoader, pack_shader_binaries,
};
use crate::shader::hash_table::DataAccessor;
use crate::shader::shader_code_watch::ShaderCodeWatch;
use crate::shader::{
    AmpereMeshProgram, CachedShaderProgram, CachedShaderStage, ComputeShaderCacheHashTable,
    GpuAccessor, GpuAccessorState, GpuChannelComputeState, GpuChannelGraphicsState,
    GpuChannelPoolState, ShaderAddresses, ShaderAsCompute, ShaderCacheHashTable, ShaderCacheState,
    ShaderCodeAccessor, ShaderDumper, ShaderInfoBuilder, ShaderSpecializationState,
    TransformFeedbackDescriptor,
};

/// Cache key for compute-emulated Ampere (`NVC797`) Task + Mesh shader programs.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct AmpereMeshKey {
    /// Optional Task (Mesh Init) shader GPU VA (`0` if mesh-only).
    pub task_va: u64,
    /// Mesh shader GPU VA.
    pub mesh_va: u64,
    /// Optional per-primitive GS SPH GPU VA (`0` if none).
    pub gs_sph_va: u64,
    /// Optional Fragment shader GPU VA (`0` if rasterizer discard / depth-only).
    pub frag_va: u64,
    /// `NVC597_SET_MESH_SHADER_A` (`0x1150`).
    pub mesh_shader_a: u32,
    /// `NVC597_SET_MESH_SHADER_B` (`0x1154`).
    pub mesh_shader_b: u32,
    /// `NVC597_SET_MESH_INIT_SHADER` (`0x1158`).
    pub mesh_init_shader: u32,
}

/// Default translation flags (skip AST expression propagation; SPIR-V backend
/// drivers optimize SSA natively and dead opcode `format!` was removed).
const DEFAULT_FLAGS: TranslationFlags = TranslationFlags::DEBUG_MODE;

/// Number of shader stages (Vertex, `TessControl`, `TessEval`, Geometry, Fragment).
const SHADER_STAGES: usize = 5;

// ---------------------------------------------------------------------------
// Inner types
// ---------------------------------------------------------------------------

/// A program queued for saving to disk.
struct ProgramToSave {
    /// The cached shader program's shaders and specialization state (saveable data).
    shaders: Vec<Option<CachedShaderStage>>,
    /// Specialization state snapshot.
    specialization_state: ShaderSpecializationState,
    /// The host program (for checking link status and extracting binary).
    host_program: Arc<dyn Program>,
    /// Optional pre-packed binary code (Vulkan SPIR-V bundles).
    binary_code: Option<Vec<u8>>,
}

/// State change callback type for shader cache loading progress.
pub type StateChangeCallback = dyn Fn(ShaderCacheState, i32, i32) + Send + Sync;

// ---------------------------------------------------------------------------
// ShaderCache
// ---------------------------------------------------------------------------

/// Compute shader programs that were used at one GPU virtual address.
#[derive(Default)]
struct ComputeVariants {
    /// Programs for the different code and specialization states, most recently
    /// used first.
    programs: Vec<Arc<CachedShaderProgram>>,
    /// Tells which of `programs` match the guest code without reading it.
    code: ShaderCodeWatch,
}

/// Runtime shader cache.
///
/// Manages compilation, caching and retrieval of GPU shader programs.
/// Generic over the renderer backend `R`.
pub struct ShaderCache<R: Renderer> {
    /// GPU context.
    context: Arc<GpuContext<R>>,
    /// Shared renderer reference (needed for `ParallelDiskCacheLoader`).
    renderer: Arc<R>,
    /// Shader code dumper.
    #[allow(dead_code)]
    dumper: ShaderDumper,
    /// Compute shader programs keyed by GPU virtual address (multi-variant to
    /// prevent specialization ping-pong across bindless/state permutations).
    cp_programs: HashMap<u64, ComputeVariants>,
    /// Graphics shader programs keyed by shader addresses (multi-variant to
    /// prevent specialization ping-pong across pipeline/attribute/texture permutations).
    gp_programs: HashMap<ShaderAddresses, Vec<Arc<CachedShaderProgram>>>,
    /// Ampere Task+Mesh shader programs keyed by stage VAs and mesh config registers.
    mesh_programs: HashMap<AmpereMeshKey, Vec<Arc<CachedShaderProgram>>>,
    /// Queue of programs awaiting disk cache save.
    programs_to_save_queue: VecDeque<ProgramToSave>,
    /// In-memory compute shader cache hash table.
    compute_shader_cache: Arc<Mutex<ComputeShaderCacheHashTable>>,
    /// In-memory graphics shader cache hash table.
    graphics_shader_cache: Arc<Mutex<ShaderCacheHashTable>>,
    /// Disk cache base path (kept for creating new storage instances).
    disk_cache_path: Option<std::path::PathBuf>,
    /// Disk cache host storage.
    disk_cache_host_storage: DiskCacheHostStorage,
    /// Background disk cache writer (None if caching disabled).
    cache_writer: Option<BackgroundDiskCacheWriter>,
    /// Low-priority thread handing the compute pipelines left over after the
    /// synchronous startup pre-warm deadline to the backend, which compiles them
    /// in the background and makes way for `gal-render`'s own compiles. Stopped
    /// with a bounded wait on shutdown.
    bg_prewarm_cancel: Arc<AtomicBool>,
    bg_prewarm_done: Arc<(Mutex<bool>, Condvar)>,
    bg_prewarm_worker: Option<std::thread::JoinHandle<()>>,
    /// Callback fired on shader cache state changes.
    state_change_callback: Option<Arc<StateChangeCallback>>,
}

impl<R: Renderer + 'static> ShaderCache<R> {
    /// Creates a new shader cache.
    ///
    /// If disk caching is enabled and a title ID is available, a persistent
    /// on-disk cache will be used. Otherwise only the in-memory cache is active.
    ///
    /// `renderer` must be a shared reference to the same renderer held by `context`.
    pub fn new(context: Arc<GpuContext<R>>, renderer: Arc<R>) -> Self {
        let disk_cache_path = Self::get_disk_cache_path(&context);
        let host_storage = DiskCacheHostStorage::new(disk_cache_path.clone());

        let capabilities = context.capabilities().clone();
        let cache_writer = if host_storage.cache_enabled() {
            // Create a separate storage instance for the writer.
            let writer_storage = DiskCacheHostStorage::new(disk_cache_path.clone());
            Some(BackgroundDiskCacheWriter::new(
                writer_storage,
                Arc::new(capabilities),
            ))
        } else {
            None
        };

        let dumper = ShaderDumper::new();

        Self {
            context,
            renderer,
            dumper,
            cp_programs: HashMap::new(),
            gp_programs: HashMap::new(),
            mesh_programs: HashMap::new(),
            programs_to_save_queue: VecDeque::new(),
            compute_shader_cache: Arc::new(Mutex::new(ComputeShaderCacheHashTable::new())),
            graphics_shader_cache: Arc::new(Mutex::new(ShaderCacheHashTable::new())),
            disk_cache_path,
            disk_cache_host_storage: host_storage,
            cache_writer,
            bg_prewarm_cancel: Arc::new(AtomicBool::new(false)),
            bg_prewarm_done: Arc::new((Mutex::new(true), Condvar::new())),
            bg_prewarm_worker: None,
            state_change_callback: None,
        }
    }

    /// Sets the callback for shader cache state changes.
    pub fn set_state_change_callback(&mut self, callback: Arc<StateChangeCallback>) {
        self.state_change_callback = Some(callback);
    }

    /// Returns the disk cache path for the current title, or `None` if caching is disabled.
    fn get_disk_cache_path(context: &GpuContext<R>) -> Option<std::path::PathBuf> {
        let config = context.config();
        if config.enable_shader_cache {
            if let Some(ref title_id) = config.title_id {
                let mut path = config.cache_dir.clone().unwrap_or_default();
                path.push("games");
                path.push(title_id.to_lowercase());
                path.push("cache");
                path.push("shader");
                return Some(path);
            }
        }
        None
    }

    /// Processes the queue of shaders that must save their binaries to the disk cache.
    ///
    /// Checks if binaries for previously compiled shaders are ready and saves them.
    pub fn process_shader_cache_queue(&mut self) {
        while let Some(program_to_save) = self.programs_to_save_queue.front() {
            let result = program_to_save.host_program.check_program_link(false);

            if result == ProgramLinkStatus::Incomplete {
                break;
            }

            let program_to_save = self.programs_to_save_queue.pop_front().unwrap();

            if result == ProgramLinkStatus::Success {
                let binary = program_to_save
                    .binary_code
                    .unwrap_or_else(|| program_to_save.host_program.get_binary());

                if let Some(ref writer) = self.cache_writer {
                    // Build a CachedShaderProgram for the writer.
                    let cached = CachedShaderProgram::new(
                        Arc::clone(&program_to_save.host_program),
                        program_to_save.specialization_state,
                        program_to_save.shaders,
                    );
                    writer.add_shader(cached, binary);
                }
            }
        }
    }

    /// Initializes the cache by loading shaders from disk.
    ///
    /// This should be called once during GPU initialization.
    pub fn initialize(&mut self, cancelled: Arc<AtomicBool>) {
        if self.disk_cache_host_storage.cache_enabled() {
            let capabilities = Arc::new(self.context.capabilities().clone());

            let state_cb: Arc<StateChangeCallback> =
                if let Some(ref cb) = self.state_change_callback {
                    Arc::clone(cb)
                } else {
                    Arc::new(|_state, _current, _total| {})
                };

            // Create a separate storage instance for the loader.
            let loader_storage = DiskCacheHostStorage::new(self.disk_cache_path.clone());
            let is_ampere = self.context.is_ampere()
                || self
                    .context
                    .config()
                    .title_id
                    .as_deref()
                    .and_then(|tid| u64::from_str_radix(tid, 16).ok())
                    .is_some_and(|tid| tid >= 0x0400_0000_0000_0000);

            let mut loader = ParallelDiskCacheLoader::new(
                capabilities,
                Arc::clone(&self.renderer),
                Arc::clone(&self.graphics_shader_cache),
                Arc::clone(&self.compute_shader_cache),
                loader_storage,
                state_cb,
                cancelled,
                is_ampere,
            );

            let remaining_prewarm = loader.load_shaders();

            if let Some((progs, next_idx)) = remaining_prewarm {
                self.stop_background_prewarm();
                self.bg_prewarm_cancel.store(false, Ordering::Release);
                let total = progs.len();
                let start_done = next_idx.load(Ordering::Relaxed);
                let remaining = total.saturating_sub(start_done);
                if remaining > 0 {
                    tracing::info!(
                        "Continuing async compute pipeline pre-warm for {remaining} remaining shaders."
                    );
                    let progs = Arc::clone(&progs);
                    let next_idx = Arc::clone(&next_idx);
                    let cancel = Arc::clone(&self.bg_prewarm_cancel);
                    let done_signal = Arc::new((Mutex::new(false), Condvar::new()));
                    let worker_done = Arc::clone(&done_signal);
                    if let Ok(h) = std::thread::Builder::new()
                        .name("GPU.CompPrewarmBg".to_string())
                        .stack_size(8 * 1024 * 1024)
                        .spawn(move || {
                            struct DoneGuard(Arc<(Mutex<bool>, Condvar)>);
                            impl Drop for DoneGuard {
                                fn drop(&mut self) {
                                    let (lock, cvar) = &*self.0;
                                    *lock.lock() = true;
                                    cvar.notify_all();
                                }
                            }
                            let _done_guard = DoneGuard(worker_done);
                            ryujinx_common::system_interop::lower_current_thread_priority();

                            // This only queues them; the backend paces the compiles.
                            while !cancel.load(Ordering::Acquire) {
                                let i = next_idx.fetch_add(1, Ordering::Relaxed);
                                if i >= progs.len() {
                                    break;
                                }
                                progs[i].prewarm_compute_pipeline_background();
                            }
                        })
                    {
                        self.bg_prewarm_done = done_signal;
                        self.bg_prewarm_worker = Some(h);
                    }
                }
            }

            let error_count = loader.error_count;
            if error_count != 0 {
                warn!(
                    "Failed to load {} shaders from the disk cache.",
                    error_count
                );
            }
        }
    }

    /// Fires the state change callback.
    #[allow(dead_code)]
    fn shader_cache_state_update(&self, state: ShaderCacheState, current: i32, total: i32) {
        if let Some(ref cb) = self.state_change_callback {
            cb(state, current, total);
        }
    }

    // -----------------------------------------------------------------------
    // Compute shader lookup
    // -----------------------------------------------------------------------

    /// Gets a compute shader from the cache.
    ///
    /// Automatically translates, compiles and adds the shader if not present.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn add_dump_glsl_va(va: u64) {
        if va != 0 {
            Self::extra_dump_vas().lock().insert(va);
        }
    }

    fn extra_dump_vas() -> &'static Mutex<std::collections::HashSet<u64>> {
        static EXTRA: std::sync::OnceLock<Mutex<std::collections::HashSet<u64>>> =
            std::sync::OnceLock::new();
        EXTRA.get_or_init(|| Mutex::new(std::collections::HashSet::new()))
    }

    fn should_dump_va(vas: &[u64], va: u64) -> bool {
        va != 0
            && (vas.contains(&va)
                || Self::extra_dump_vas().lock().contains(&va)
                || (crate::frame_dump::is_active() && vas.contains(&1)))
    }

    fn dump_glsl_targets() -> Option<(String, Vec<u64>)> {
        static CFG: std::sync::OnceLock<Option<(String, Vec<u64>)>> = std::sync::OnceLock::new();
        CFG.get_or_init(|| {
            let dir = std::env::var("RYUJINX_DUMP_GLSL_DIR").ok()?;
            let vas: Vec<u64> = std::env::var("RYUJINX_DUMP_GLSL_VAS")
                .ok()?
                .split(',')
                .filter_map(|s| {
                    let s = s.trim().trim_start_matches("0x").trim_start_matches("0X");
                    u64::from_str_radix(s, 16).ok()
                })
                .collect();
            if vas.is_empty() {
                None
            } else {
                let _ = std::fs::create_dir_all(&dir);
                Some((dir, vas))
            }
        })
        .clone()
    }

    fn maybe_dump_glsl_compute(
        pool_state: &GpuChannelPoolState,
        compute_state: &GpuChannelComputeState,
        gpu_va: u64,
        sampler_pool_maximum_id: i32,
        capabilities: &Capabilities,
        buffer_manager: &BufferManager,
        memory_manager: &Arc<MemoryManager>,
        is_ampere: bool,
    ) {
        let Some((dir, vas)) = Self::dump_glsl_targets() else {
            return;
        };
        if !Self::should_dump_va(&vas, gpu_va) {
            return;
        }
        static DUMPED: std::sync::OnceLock<Mutex<std::collections::HashSet<u64>>> =
            std::sync::OnceLock::new();
        if !DUMPED
            .get_or_init(|| Mutex::new(std::collections::HashSet::new()))
            .lock()
            .insert(gpu_va)
        {
            return;
        }
        let bm = Arc::new(buffer_manager.clone_uniform_binding_state());
        let spec_state_arc = Arc::new(Mutex::new(ShaderSpecializationState::new_compute(
            compute_state,
        )));
        let gpu_accessor_state = GpuAccessorState::new(
            sampler_pool_maximum_id,
            *pool_state,
            *compute_state,
            GpuChannelGraphicsState::default(),
            Some(Arc::clone(&spec_state_arc)),
            None,
        );
        gpu_accessor_state
            .resource_counts
            .initialize_reserved_counts(capabilities.supports_transform_feedback, false, false);
        let mut gl_caps = capabilities.clone();
        gl_caps.api = TargetApi::OpenGl;
        let gpu_accessor = GpuAccessor::new_compute(
            gl_caps,
            Arc::clone(&bm),
            Arc::clone(memory_manager),
            gpu_accessor_state,
        );
        let mut tc = Self::decode_compute_shader(
            Box::new(gpu_accessor),
            TargetApi::OpenGl,
            gpu_va,
            is_ampere,
        );
        let program = tc.translate(false);
        if let Some(code) = program.code.as_deref() {
            let path = format!("{dir}/cs_{gpu_va:010x}.glsl");
            let _ = std::fs::write(&path, code);
            eprintln!("[dump-glsl] wrote {path} ({} bytes)", code.len());
        }
    }

    fn maybe_dump_glsl_graphics(
        capabilities: &Capabilities,
        pool_state: &GpuChannelPoolState,
        graphics_state: &GpuChannelGraphicsState,
        addresses: ShaderAddresses,
        sampler_pool_maximum_id: i32,
        buffer_manager: &BufferManager,
        memory_manager: &Arc<MemoryManager>,
        is_ampere: bool,
        ampere_root_table: &Option<Arc<[u8; crate::constants::AMPERE_ROOT_TABLE_BYTES]>>,
    ) {
        let Some((dir, vas)) = Self::dump_glsl_targets() else {
            return;
        };
        let addrs = addresses.as_array();
        if !addrs.iter().any(|va| Self::should_dump_va(&vas, *va)) {
            return;
        }
        static DUMPED: std::sync::OnceLock<Mutex<std::collections::HashSet<u64>>> =
            std::sync::OnceLock::new();
        let bm = Arc::new(buffer_manager.clone_uniform_binding_state());
        let mut gl_caps = capabilities.clone();
        gl_caps.api = TargetApi::OpenGl;
        let base_flags = if is_ampere {
            DEFAULT_FLAGS | TranslationFlags::AMPERE
        } else {
            DEFAULT_FLAGS
        };
        let mut to_dump = [false; SHADER_STAGES];
        {
            let mut dumped = DUMPED
                .get_or_init(|| Mutex::new(std::collections::HashSet::new()))
                .lock();
            for stage_index in 0..SHADER_STAGES {
                let va = addrs[stage_index + 1];
                if Self::should_dump_va(&vas, va) && dumped.insert(va) {
                    to_dump[stage_index] = true;
                }
            }
        }
        if !to_dump.iter().any(|&b| b) {
            return;
        }
        let mut contexts: Vec<Option<TranslatorContext>> =
            (0..SHADER_STAGES).map(|_| None).collect();
        let mut next_stage_ref: Option<usize> = None;
        for stage_index in (0..SHADER_STAGES).rev() {
            let va = addrs[stage_index + 1];
            if va == 0 {
                continue;
            }
            let spec_state_arc = Arc::new(Mutex::new(ShaderSpecializationState::new_graphics(
                graphics_state,
                None,
                None,
            )));
            let mut state = GpuAccessorState::new(
                sampler_pool_maximum_id,
                *pool_state,
                GpuChannelComputeState::default(),
                *graphics_state,
                Some(spec_state_arc),
                None,
            );
            state.ampere_root_table = ampere_root_table.clone();
            state.resource_counts.initialize_reserved_counts(
                capabilities.supports_transform_feedback,
                false,
                false,
            );
            let acc = GpuAccessor::new_graphics(
                gl_caps.clone(),
                Arc::clone(&bm),
                Arc::clone(memory_manager),
                state,
                stage_index as i32,
                addresses.geometry != 0,
            );
            let mut tc =
                Self::decode_graphics_shader(Box::new(acc), TargetApi::OpenGl, base_flags, va);
            if let Some(next_idx) = next_stage_ref {
                if let Some(ref next) = contexts[next_idx] {
                    tc.set_next_stage(next);
                }
            }
            next_stage_ref = Some(stage_index);
            contexts[stage_index] = Some(tc);
        }
        for stage_index in 0..SHADER_STAGES {
            if !to_dump[stage_index] {
                continue;
            }
            let va = addrs[stage_index + 1];
            if let Some(mut tc) = contexts[stage_index].take() {
                let prog = tc.translate(false);
                if let Some(code) = prog.code.as_deref() {
                    let path = format!("{dir}/gfx_s{stage_index}_{va:010x}.glsl");
                    let _ = std::fs::write(&path, code);
                    eprintln!("[dump-glsl] wrote {path} ({} bytes)", code.len());
                }
            }
        }
    }

    /// Retrieves or compiles a compute shader for the given GPU address.
    pub fn get_compute_shader(
        &mut self,
        code_accessor: &ShaderCodeAccessor<'_>,
        pool_state: &GpuChannelPoolState,
        compute_state: &GpuChannelComputeState,
        gpu_va: u64,
        sampler_pool_maximum_id: i32,
        capabilities: &Capabilities,
        buffer_manager: &BufferManager,
        memory_manager: &Arc<MemoryManager>,
        cb_use_mask_provider: &dyn Fn(bool, usize) -> u32,
        is_ampere: bool,
    ) -> Arc<CachedShaderProgram> {
        Self::maybe_dump_glsl_compute(
            pool_state,
            compute_state,
            gpu_va,
            sampler_pool_maximum_id,
            capabilities,
            buffer_manager,
            memory_manager,
            is_ampere,
        );
        // Fast path: check direct multi-variant lookup (MRU-ordered).
        if let Some(ComputeVariants { programs, code }) = self.cp_programs.get_mut(&gpu_va) {
            for idx in 0..programs.len() {
                let cached = &programs[idx];
                // The state is much cheaper to check than the code.
                if cached.specialization_state.matches_compute(
                    pool_state,
                    compute_state,
                    true,
                    cb_use_mask_provider,
                ) && code.is_code_equal(memory_manager, gpu_va, cached, || {
                    Self::is_code_equal(&cached.shaders[0], code_accessor)
                }) {
                    if idx != 0 {
                        programs.swap(0, idx);
                    }
                    return Arc::clone(&programs[0]);
                }
            }
        }

        // Check hash table cache.
        {
            let cache = self.compute_shader_cache.lock();
            if let Some((program, _cached_guest_code)) = cache.try_find(
                code_accessor,
                pool_state,
                compute_state,
                cb_use_mask_provider,
            ) {
                Self::insert_unique_variant(
                    &mut self.cp_programs.entry(gpu_va).or_default().programs,
                    Arc::clone(&program),
                );
                return program;
            }
        }

        // Not cached -- translate and compile.
        let buffer_manager = Arc::new(buffer_manager.clone_uniform_binding_state());
        let prof = ryujinx_common::performance_counter::perf_prof::enabled();
        let t_trans = prof.then(std::time::Instant::now);
        let spec_state_arc = Arc::new(Mutex::new(ShaderSpecializationState::new_compute(
            compute_state,
        )));
        let gpu_accessor_state = GpuAccessorState::new(
            sampler_pool_maximum_id,
            *pool_state,
            *compute_state,
            GpuChannelGraphicsState::default(),
            Some(Arc::clone(&spec_state_arc)),
            None,
        );
        gpu_accessor_state
            .resource_counts
            .initialize_reserved_counts(capabilities.supports_transform_feedback, false, false);

        let gpu_accessor = GpuAccessor::new_compute(
            capabilities.clone(),
            Arc::clone(&buffer_manager),
            Arc::clone(memory_manager),
            gpu_accessor_state,
        );

        let mut tc = Self::decode_compute_shader(
            Box::new(gpu_accessor),
            capabilities.api,
            gpu_va,
            is_ampere,
        );

        let program = tc.translate(false);
        let cb1_addr = buffer_manager.get_compute_uniform_buffer_address(1);
        let cb1_data = Self::read_cb1_data(memory_manager, cb1_addr, tc.cb1_data_size());
        let code = Self::read_shader_code(memory_manager, Some(code_accessor), gpu_va, tc.size());
        drop(tc);
        let spec_state = Arc::try_unwrap(spec_state_arc)
            .expect("compute spec state still shared")
            .into_inner();

        let shader_sources = vec![Self::create_shader_source(&program)];
        let info = ShaderInfoBuilder::build_for_compute(capabilities.clone(), &program.info, false);
        if let Some(t0) = t_trans {
            ryujinx_common::performance_counter::perf_prof::record_shader_translate(
                u64::try_from(t0.elapsed().as_nanos()).unwrap_or(u64::MAX),
            );
        }

        let t_prog = prof.then(std::time::Instant::now);
        let host_program = Arc::new(
            self.context
                .renderer()
                .create_program(&shader_sources, info),
        ) as Arc<dyn Program>;
        if let Some(t0) = t_prog {
            ryujinx_common::performance_counter::perf_prof::record_shader_create_prog(
                u64::try_from(t0.elapsed().as_nanos()).unwrap_or(u64::MAX),
            );
        }

        let shader_stage = CachedShaderStage::new(Some(program.info), code, Some(cb1_data));

        let cp_shader = Arc::new(CachedShaderProgram::new(
            Arc::clone(&host_program),
            spec_state,
            vec![Some(shader_stage)],
        ));

        {
            let mut cache = self.compute_shader_cache.lock();
            cache.add(Arc::clone(&cp_shader));
        }

        self.enqueue_program_to_save(&cp_shader, Arc::clone(&host_program), &shader_sources);
        Self::insert_unique_variant(
            &mut self.cp_programs.entry(gpu_va).or_default().programs,
            Arc::clone(&cp_shader),
        );

        cp_shader
    }

    // -----------------------------------------------------------------------
    // Graphics shader lookup
    // -----------------------------------------------------------------------

    /// Looks for a graphics program that was used at `addresses` before and
    /// matches the current state.
    ///
    /// Unlike [`Self::get_graphics_shader`], which has to be called on a miss,
    /// this does not need any of the state that only matters for compiling.
    pub fn find_used_graphics_shader(
        &mut self,
        capabilities: &Capabilities,
        pool_state: &GpuChannelPoolState,
        graphics_state: &GpuChannelGraphicsState,
        addresses: &ShaderAddresses,
        cb_use_mask_provider: &dyn Fn(bool, usize) -> u32,
    ) -> Option<Arc<CachedShaderProgram>> {
        if Self::dump_glsl_targets().is_some() {
            // Dumping happens on the regular path.
            return None;
        }
        self.find_graphics_variant(
            capabilities,
            pool_state,
            graphics_state,
            addresses,
            cb_use_mask_provider,
        )
    }

    /// Direct multi-variant lookup (MRU-ordered).
    fn find_graphics_variant(
        &mut self,
        capabilities: &Capabilities,
        pool_state: &GpuChannelPoolState,
        graphics_state: &GpuChannelGraphicsState,
        addresses: &ShaderAddresses,
        cb_use_mask_provider: &dyn Fn(bool, usize) -> u32,
    ) -> Option<Arc<CachedShaderProgram>> {
        let may_convert = Self::may_convert_vtg_to_compute(capabilities);
        let variants = self.gp_programs.get_mut(addresses)?;
        let idx = variants.iter().position(|cached| {
            Self::is_graphics_shader_equal(
                capabilities,
                pool_state,
                graphics_state,
                cached,
                may_convert,
                cb_use_mask_provider,
            )
        })?;
        if idx != 0 {
            variants.swap(0, idx);
        }
        Some(Arc::clone(&variants[0]))
    }

    /// Gets a graphics shader program from the cache.
    ///
    /// This includes all specified shader stages. Automatically translates,
    /// compiles and adds shaders not already cached.
    #[allow(clippy::too_many_arguments)]
    pub fn get_graphics_shader(
        &mut self,
        capabilities: &Capabilities,
        pool_state: &GpuChannelPoolState,
        graphics_state: &GpuChannelGraphicsState,
        addresses: ShaderAddresses,
        sampler_pool_maximum_id: i32,
        pipeline: Option<ProgramPipelineState>,
        transform_feedback_descriptors: Option<Vec<TransformFeedbackDescriptor>>,
        buffer_manager: &BufferManager,
        memory_manager: &Arc<MemoryManager>,
        cb_use_mask_provider: &dyn Fn(bool, usize) -> u32,
        is_ampere: bool,
        ampere_root_table: Option<Arc<[u8; crate::constants::AMPERE_ROOT_TABLE_BYTES]>>,
    ) -> Arc<CachedShaderProgram> {
        Self::maybe_dump_glsl_graphics(
            capabilities,
            pool_state,
            graphics_state,
            addresses,
            sampler_pool_maximum_id,
            buffer_manager,
            memory_manager,
            is_ampere,
            &ampere_root_table,
        );
        let may_convert = Self::may_convert_vtg_to_compute(capabilities);

        // Fast path: programs already used at these addresses.
        if let Some(program) = self.find_graphics_variant(
            capabilities,
            pool_state,
            graphics_state,
            &addresses,
            cb_use_mask_provider,
        ) {
            return program;
        }

        // Lazy guest code accessors, one per non-zero stage address: only the
        // exact byte prefixes queried by the partitioned hash table are read
        // from guest memory (mirrors C# `ShaderCodeAccessor`).
        let addresses_for_code = addresses.as_array();
        let owned_accessors: [Option<ShaderCodeAccessor<'_>>; 6] = std::array::from_fn(|index| {
            let address = addresses_for_code[index];
            if address == 0 {
                return None;
            }
            Some(ShaderCodeAccessor::new_lazy(memory_manager, address))
        });
        let code_accessors: [Option<&ShaderCodeAccessor<'_>>; 6] =
            std::array::from_fn(|index| owned_accessors[index].as_ref());

        // Check hash table cache.
        {
            let cache = self.graphics_shader_cache.lock();
            let (found, _cached_guest_code) = cache.try_find(
                capabilities,
                pool_state,
                graphics_state,
                &code_accessors,
                may_convert,
                cb_use_mask_provider,
            );
            if let Some(program) = found {
                Self::insert_unique_variant(
                    self.gp_programs.entry(addresses).or_default(),
                    Arc::clone(&program),
                );
                return program;
            }
        }

        // Not cached -- translate and compile all stages.
        let buffer_manager = Arc::new(buffer_manager.clone_uniform_binding_state());
        let prof = ryujinx_common::performance_counter::perf_prof::enabled();
        let t_trans = prof.then(std::time::Instant::now);
        let tf_enabled = transform_feedback_descriptors.is_some();
        let spec_state_arc = Arc::new(Mutex::new(ShaderSpecializationState::new_graphics(
            graphics_state,
            pipeline,
            transform_feedback_descriptors.clone(),
        )));
        // Shared across every stage of this graphics program (C# reference semantics).
        let mut shared_accessor_state = GpuAccessorState::new(
            sampler_pool_maximum_id,
            *pool_state,
            GpuChannelComputeState::default(),
            *graphics_state,
            Some(Arc::clone(&spec_state_arc)),
            transform_feedback_descriptors,
        );
        shared_accessor_state.ampere_root_table = ampere_root_table;

        let api = capabilities.api;
        let addresses_array = addresses.as_array();

        // Build translator contexts for each stage.
        // Can't use vec![None; N] because TranslatorContext is not Clone.
        let mut translator_contexts: Vec<Option<TranslatorContext>> =
            (0..=SHADER_STAGES).map(|_| None).collect();
        let mut next_stage_ref: Option<usize> = None;

        let base_flags = if is_ampere {
            DEFAULT_FLAGS | TranslationFlags::AMPERE
        } else {
            DEFAULT_FLAGS
        };

        // Decode stages in reverse order to chain next_stage.
        for stage_index in (0..SHADER_STAGES).rev() {
            let gpu_va = addresses_array[stage_index + 1];

            if gpu_va != 0 {
                let has_geometry = addresses.geometry != 0;

                let gpu_accessor = GpuAccessor::new_graphics(
                    capabilities.clone(),
                    Arc::clone(&buffer_manager),
                    Arc::clone(memory_manager),
                    shared_accessor_state.clone(),
                    stage_index as i32,
                    has_geometry,
                );

                let mut current_stage =
                    Self::decode_graphics_shader(Box::new(gpu_accessor), api, base_flags, gpu_va);

                if let Some(next_idx) = next_stage_ref {
                    if let Some(ref next) = translator_contexts[next_idx] {
                        current_stage.set_next_stage(next);
                    }
                }

                if stage_index == 0 && addresses.vertex_a != 0 {
                    let va_gpu_accessor = GpuAccessor::new_graphics(
                        capabilities.clone(),
                        Arc::clone(&buffer_manager),
                        Arc::clone(memory_manager),
                        shared_accessor_state.clone(),
                        0,
                        has_geometry,
                    );
                    let vertex_a_ctx = Self::decode_graphics_shader(
                        Box::new(va_gpu_accessor),
                        api,
                        base_flags | TranslationFlags::VERTEX_A,
                        addresses.vertex_a,
                    );
                    translator_contexts[0] = Some(vertex_a_ctx);
                }

                next_stage_ref = Some(stage_index + 1);
                translator_contexts[stage_index + 1] = Some(current_stage);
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
        let vertex_to_compute = Self::should_convert_vertex_to_compute(
            capabilities,
            vertex_has_store,
            geometry_has_store,
            has_geometry_shader,
        );
        let geometry_to_compute =
            Self::should_convert_geometry_to_compute(capabilities, geometry_has_store);
        shared_accessor_state
            .resource_counts
            .initialize_reserved_counts(
                capabilities.supports_transform_feedback,
                tf_enabled,
                vertex_to_compute,
            );

        // Can't use vec![None; N] because CachedShaderStage is not Clone.
        let mut shaders: Vec<Option<CachedShaderStage>> =
            (0..=SHADER_STAGES).map(|_| None).collect();
        let mut shader_sources: Vec<ShaderSource> = Vec::new();

        let mut info_builder =
            ShaderInfoBuilder::new(capabilities.clone(), tf_enabled, vertex_to_compute);

        // Set vertex output map for geometry -> compute conversion.
        if geometry_to_compute {
            // Need to temporarily take both and put them back.
            let mut geo_ctx = translator_contexts[4].take();
            let vertex_ctx = translator_contexts[1].as_ref();
            if let (Some(geo), Some(vtx)) = (&mut geo_ctx, vertex_ctx) {
                geo.set_vertex_output_map_for_geometry_as_compute(vtx);
            }
            translator_contexts[4] = geo_ctx;
        }

        let mut vertex_as_compute: Option<ShaderAsCompute> = None;
        let mut geometry_as_compute: Option<ShaderAsCompute> = None;
        let last_in_vertex_index = if geometry_to_compute { 4 } else { 1 };
        let mut previous_stage_index: Option<usize> = None;

        for stage_index in 0..SHADER_STAGES {
            if translator_contexts[stage_index + 1].is_some() {
                let as_compute = (stage_index == 0 && vertex_to_compute)
                    || (stage_index == 3 && geometry_to_compute);

                let mut program: ShaderProgram;

                if stage_index == 0 && translator_contexts[0].is_some() {
                    // Dual vertex (Vertex A + B).
                    let mut vertex_a = translator_contexts[0].take().unwrap();
                    let current = translator_contexts[1].as_mut().unwrap();

                    let translated = current.translate_dual(&mut vertex_a, as_compute);

                    let cb1_addr = buffer_manager.get_graphics_uniform_buffer_address(0, 1);
                    let cb1_a =
                        Self::read_cb1_data(memory_manager, cb1_addr, vertex_a.cb1_data_size());
                    let cb1_b =
                        Self::read_cb1_data(memory_manager, cb1_addr, current.cb1_data_size());
                    let code_a = Self::read_shader_code(
                        memory_manager,
                        code_accessors[0],
                        vertex_a.address(),
                        vertex_a.size(),
                    );
                    let code_b = Self::read_shader_code(
                        memory_manager,
                        code_accessors[1],
                        current.address(),
                        current.size(),
                    );

                    shaders[0] = Some(CachedShaderStage::new(None, code_a, Some(cb1_a)));
                    shaders[1] = Some(CachedShaderStage::new(
                        Some(translated.info.clone()),
                        code_b,
                        Some(cb1_b),
                    ));
                    program = translated;
                } else {
                    let current = translator_contexts[stage_index + 1].as_mut().unwrap();
                    let translated = current.translate(as_compute);

                    let cb1_addr =
                        buffer_manager.get_graphics_uniform_buffer_address(stage_index, 1);
                    let cb1_data =
                        Self::read_cb1_data(memory_manager, cb1_addr, current.cb1_data_size());
                    let code = Self::read_shader_code(
                        memory_manager,
                        code_accessors.get(stage_index + 1).copied().flatten(),
                        current.address(),
                        current.size(),
                    );

                    shaders[stage_index + 1] = Some(CachedShaderStage::new(
                        Some(translated.info.clone()),
                        code,
                        Some(cb1_data),
                    ));
                    program = translated;
                }

                if as_compute {
                    let current = translator_contexts[stage_index + 1].as_ref().unwrap();
                    let reservations = current.get_resource_reservations();

                    let source = ShaderSource {
                        code: program.code.clone(),
                        binary_code: program.binary_code.clone(),
                        stage: ShaderStage::Compute,
                        language: program.language,
                    };
                    let as_compute_info = ShaderInfoBuilder::build_for_vertex_as_compute(
                        capabilities.clone(),
                        &program.info,
                        tf_enabled,
                        false,
                    );
                    let as_compute_host = Arc::new(
                        self.context
                            .renderer()
                            .create_program(&[source], as_compute_info),
                    ) as Arc<dyn Program>;

                    let sac =
                        ShaderAsCompute::new(as_compute_host, program.info.clone(), reservations);

                    if stage_index == 0 {
                        vertex_as_compute = Some(sac);
                        // Replace the main pipeline vertex program with the
                        // passthrough that reads computed vertex outputs from the
                        // storage buffer (mirrors C# `ShaderCache.cs:433`).
                        if let Some(ref last_in_vertex) = translator_contexts[last_in_vertex_index]
                        {
                            program = last_in_vertex.generate_vertex_passthrough_for_compute();
                        }
                    } else {
                        geometry_as_compute = Some(sac);
                        // Geometry as compute doesn't add a source to the main pipeline.
                        continue;
                    }
                }

                // Add shader source for main pipeline.
                if !as_compute || stage_index == 0 {
                    shader_sources.push(Self::create_shader_source(&program));
                    info_builder.add_stage_info(&program.info, vertex_to_compute);
                }
                previous_stage_index = Some(stage_index + 1);
            } else if stage_index == 3 && !capabilities.supports_layer_vertex_tessellation {
                // If the previous stage wrote `gl_Layer` and the host cannot emit
                // layer outputs from vertex/tessellation stages, synthesize a
                // passthrough geometry shader (mirrors C# `ShaderCache.cs:454`).
                if let Some(prev_idx) = previous_stage_index {
                    if let Some(ref prev_ctx) = translator_contexts[prev_idx] {
                        if prev_ctx.layer_output_written {
                            let gs_passthrough = prev_ctx.generate_geometry_passthrough();
                            shader_sources.push(Self::create_shader_source(&gs_passthrough));
                        }
                    }
                }
            }
        }

        drop(translator_contexts);
        drop(shared_accessor_state);
        let spec_state = Arc::try_unwrap(spec_state_arc)
            .expect("graphics spec state still shared")
            .into_inner();

        let info = info_builder.build(pipeline, false);
        if let Some(t0) = t_trans {
            ryujinx_common::performance_counter::perf_prof::record_shader_translate(
                u64::try_from(t0.elapsed().as_nanos()).unwrap_or(u64::MAX),
            );
        }

        let t_prog = prof.then(std::time::Instant::now);
        let host_program = Arc::new(
            self.context
                .renderer()
                .create_program(&shader_sources, info),
        ) as Arc<dyn Program>;
        if let Some(t0) = t_prog {
            ryujinx_common::performance_counter::perf_prof::record_shader_create_prog(
                u64::try_from(t0.elapsed().as_nanos()).unwrap_or(u64::MAX),
            );
        }

        let gp_shader = Arc::new(CachedShaderProgram::with_compute_variants(
            Arc::clone(&host_program),
            vertex_as_compute,
            geometry_as_compute,
            spec_state,
            shaders,
        ));

        {
            let mut cache = self.graphics_shader_cache.lock();
            cache.add(Arc::clone(&gp_shader));
        }

        // Don't cache shaders that have been converted to compute.
        if gp_shader.vertex_as_compute.is_none() {
            self.enqueue_program_to_save(&gp_shader, Arc::clone(&host_program), &shader_sources);
        }

        Self::insert_unique_variant(
            self.gp_programs.entry(addresses).or_default(),
            Arc::clone(&gp_shader),
        );

        gp_shader
    }

    // -----------------------------------------------------------------------
    // Ampere Task + Mesh shader lookup
    // -----------------------------------------------------------------------

    /// State that Ampere Task + Mesh programs are specialized for.
    ///
    /// Mesh/Task shaders never consume vertex attribute formats; normalizing
    /// `attribute_types` keeps intervening VS draws from thrashing specialization.
    fn mesh_graphics_state(graphics_state: &GpuChannelGraphicsState) -> GpuChannelGraphicsState {
        let mut mesh_graphics_state = *graphics_state;
        mesh_graphics_state.attribute_types = Default::default();
        mesh_graphics_state
    }

    /// Looks for an Ampere Task + Mesh program that was used with `key` before
    /// and matches the current state.
    ///
    /// Unlike [`Self::get_ampere_mesh_shader`], which has to be called on a miss,
    /// this does not need any of the state that only matters for compiling.
    #[must_use]
    pub fn find_used_ampere_mesh_shader(
        &self,
        capabilities: &Capabilities,
        pool_state: &GpuChannelPoolState,
        graphics_state: &GpuChannelGraphicsState,
        key: &AmpereMeshKey,
        cb_use_mask_provider: &dyn Fn(bool, usize) -> u32,
    ) -> Option<Arc<CachedShaderProgram>> {
        let mesh_graphics_state = Self::mesh_graphics_state(graphics_state);
        self.mesh_programs
            .get(key)?
            .iter()
            .find(|existing| {
                Self::is_graphics_shader_equal(
                    capabilities,
                    pool_state,
                    &mesh_graphics_state,
                    existing,
                    false,
                    cb_use_mask_provider,
                )
            })
            .cloned()
    }

    /// Gets (or compiles) a compute-emulated Ampere (`NVC797`) Task + Mesh
    /// shader pipeline paired with its passthrough VS + Fragment graphics program.
    #[allow(clippy::too_many_arguments, clippy::too_many_lines)]
    pub fn get_ampere_mesh_shader(
        &mut self,
        capabilities: &Capabilities,
        pool_state: &GpuChannelPoolState,
        graphics_state: &GpuChannelGraphicsState,
        key: AmpereMeshKey,
        sampler_pool_maximum_id: i32,
        pipeline: Option<ProgramPipelineState>,
        buffer_manager: &BufferManager,
        memory_manager: &Arc<MemoryManager>,
        cb_use_mask_provider: &dyn Fn(bool, usize) -> u32,
        ampere_root_table: Option<Arc<[u8; crate::constants::AMPERE_ROOT_TABLE_BYTES]>>,
    ) -> Arc<CachedShaderProgram> {
        use ryujinx_graphics_gal::PrimitiveTopology;
        use ryujinx_graphics_shader::translation::mesh_emulation::{
            AmpereMeshStageKind, MeshRecordLayout, compute_stage_memory_layout,
        };
        use ryujinx_graphics_shader::translation::resource_reservations::ResourceReservations;
        use ryujinx_graphics_shader::translation::shader_header::ShaderHeader;

        if let Some(program) = self.find_used_ampere_mesh_shader(
            capabilities,
            pool_state,
            graphics_state,
            &key,
            cb_use_mask_provider,
        ) {
            return program;
        }
        let mesh_graphics_state = Self::mesh_graphics_state(graphics_state);

        let buffer_manager = Arc::new(buffer_manager.clone_uniform_binding_state());
        let api = capabilities.api;
        let base_flags = DEFAULT_FLAGS | TranslationFlags::AMPERE;
        let has_task = key.task_va != 0;

        // Decode NVC597/NVC797 mesh configuration registers.
        let (out_topology, indices_per_prim) = match key.mesh_shader_a & 0xf {
            0 => (PrimitiveTopology::Points, 1u32),
            1 => (PrimitiveTopology::Lines, 2u32),
            _ => (PrimitiveTopology::Triangles, 3u32),
        };
        let max_vertices = ((key.mesh_shader_a >> 4) & 0x1ff).max(1);
        let max_primitives = ((key.mesh_shader_a >> 13) & 0x3ff).max(1);
        let mesh_smem_bytes = ((key.mesh_shader_b >> 8) & 0x1ff) * 128;
        let mesh_threads = match (key.mesh_shader_b >> 20) & 0x3f {
            0 => 32,
            n => n.clamp(1, 64),
        };
        let task_threads = match key.mesh_init_shader & 0x3f {
            0 => 32,
            n => n.clamp(1, 64),
        };
        let task_local_bytes = ((key.mesh_init_shader >> 12) & 0x1ff) * 128;
        let task_payload_bytes = ((key.mesh_init_shader >> 22) & 0x1ff) * 128;

        let spec_state_arc = Arc::new(Mutex::new(ShaderSpecializationState::new_graphics(
            &mesh_graphics_state,
            pipeline,
            None,
        )));
        let mut shared_accessor_state = GpuAccessorState::new(
            sampler_pool_maximum_id,
            *pool_state,
            GpuChannelComputeState::default(),
            mesh_graphics_state,
            Some(Arc::clone(&spec_state_arc)),
            None,
        );
        shared_accessor_state.ampere_root_table = ampere_root_table;
        // Reserve CB 1 + SB 0/1/2 + BufferTextures matching VtgAsCompute layout.
        shared_accessor_state
            .resource_counts
            .initialize_reserved_counts(capabilities.supports_transform_feedback, false, true);

        // Probe Mesh SPH (and optional GS SPH for per-primitive attributes).
        let probe_acc = GpuAccessor::new_graphics(
            capabilities.clone(),
            Arc::clone(&buffer_manager),
            Arc::clone(memory_manager),
            shared_accessor_state.clone(),
            if has_task { 2 } else { 0 },
            false,
        );
        let mesh_hdr = ShaderHeader::new(&probe_acc, key.mesh_va);
        let vertex_comps = mesh_hdr.collect_vtg_output_components();
        let prim_comps = if key.gs_sph_va != 0 {
            ShaderHeader::new(&probe_acc, key.gs_sph_va).collect_vtg_output_components()
        } else {
            Vec::new()
        };
        drop(probe_acc);

        let record = MeshRecordLayout::build(
            &vertex_comps,
            &prim_comps,
            capabilities.supports_layer_vertex_tessellation,
            capabilities.supports_viewport_index_vertex_tessellation,
        );

        let mut shaders: Vec<Option<CachedShaderStage>> =
            (0..=SHADER_STAGES).map(|_| None).collect();

        // 1. Optional Task shader (binding group 0 = Vertex).
        let mut task_as_compute: Option<ShaderAsCompute> = None;
        let mut task_smem_total = 0i32;
        let mut payload_stride_words = 32u32;
        if has_task {
            let task_cfg = AmpereMeshStageKind::Task {
                thread_count: task_threads,
                payload_bytes: task_payload_bytes,
                local_buffer_bytes: task_local_bytes,
            };
            let mut task_layout = compute_stage_memory_layout(&task_cfg, false);
            let task_acc = GpuAccessor::new_graphics(
                capabilities.clone(),
                Arc::clone(&buffer_manager),
                Arc::clone(memory_manager),
                shared_accessor_state.clone(),
                0,
                false,
            )
            .with_ampere_stage_memory(task_layout.offsets);
            let mut task_ctx =
                Self::decode_graphics_shader(Box::new(task_acc), api, base_flags, key.task_va);
            if task_ctx.uses_ampere_lds_sts() {
                task_layout = compute_stage_memory_layout(&task_cfg, true);
                let task_acc2 = GpuAccessor::new_graphics(
                    capabilities.clone(),
                    Arc::clone(&buffer_manager),
                    Arc::clone(memory_manager),
                    shared_accessor_state.clone(),
                    0,
                    false,
                )
                .with_ampere_stage_memory(task_layout.offsets);
                task_ctx =
                    Self::decode_graphics_shader(Box::new(task_acc2), api, base_flags, key.task_va);
            }
            task_ctx.definitions_mut().stage = ShaderStage::Vertex;
            let task_prog = task_ctx.translate_ampere_mesh(&task_cfg, &task_layout, None);
            task_smem_total = task_layout.total_smem_bytes;
            payload_stride_words = task_layout.payload_words.max(32);

            let cb1_addr = buffer_manager.get_graphics_uniform_buffer_address(0, 1);
            let cb1_data = Self::read_cb1_data(memory_manager, cb1_addr, task_ctx.cb1_data_size());
            let code =
                Self::read_shader_code(memory_manager, None, task_ctx.address(), task_ctx.size());
            shaders[1] = Some(CachedShaderStage::new(
                Some(task_prog.info.clone()),
                code,
                Some(cb1_data),
            ));

            let task_src = ShaderSource {
                code: task_prog.code.clone(),
                binary_code: task_prog.binary_code.clone(),
                stage: ShaderStage::Compute,
                language: task_prog.language,
            };
            let task_info = ShaderInfoBuilder::build_for_vertex_as_compute(
                capabilities.clone(),
                &task_prog.info,
                false,
                false,
            );
            let task_host = Arc::new(
                self.context
                    .renderer()
                    .create_program(&[task_src], task_info),
            ) as Arc<dyn Program>;
            task_as_compute = Some(ShaderAsCompute::new(
                task_host,
                task_prog.info,
                ResourceReservations::new(false, true),
            ));
        }

        // 2. Mesh shader (binding group 2 = TessEval if Task present, else 0 = Vertex).
        let mesh_stage_idx: usize = if has_task { 2 } else { 0 };
        let mesh_stage_enum = if has_task {
            ShaderStage::TessellationEvaluation
        } else {
            ShaderStage::Vertex
        };
        let mesh_cfg = AmpereMeshStageKind::Mesh {
            has_task_shader: has_task,
            thread_count: mesh_threads,
            max_vertices,
            max_primitives,
            indices_per_prim,
            payload_bytes: task_payload_bytes,
            mesh_smem_bytes,
            vertex_comps: vertex_comps.clone(),
            prim_comps: prim_comps.clone(),
        };
        let mut mesh_layout = compute_stage_memory_layout(&mesh_cfg, false);
        let mesh_acc = GpuAccessor::new_graphics(
            capabilities.clone(),
            Arc::clone(&buffer_manager),
            Arc::clone(memory_manager),
            shared_accessor_state.clone(),
            mesh_stage_idx as i32,
            false,
        )
        .with_ampere_stage_memory(mesh_layout.offsets);
        let mut mesh_ctx =
            Self::decode_graphics_shader(Box::new(mesh_acc), api, base_flags, key.mesh_va);
        if mesh_ctx.uses_ampere_lds_sts() {
            mesh_layout = compute_stage_memory_layout(&mesh_cfg, true);
            let mesh_acc2 = GpuAccessor::new_graphics(
                capabilities.clone(),
                Arc::clone(&buffer_manager),
                Arc::clone(memory_manager),
                shared_accessor_state.clone(),
                mesh_stage_idx as i32,
                false,
            )
            .with_ampere_stage_memory(mesh_layout.offsets);
            mesh_ctx =
                Self::decode_graphics_shader(Box::new(mesh_acc2), api, base_flags, key.mesh_va);
        }
        mesh_ctx.definitions_mut().stage = mesh_stage_enum;
        let mesh_prog = mesh_ctx.translate_ampere_mesh(&mesh_cfg, &mesh_layout, Some(&record));

        let cb1_addr = buffer_manager.get_graphics_uniform_buffer_address(mesh_stage_idx, 1);
        let cb1_data = Self::read_cb1_data(memory_manager, cb1_addr, mesh_ctx.cb1_data_size());
        let code =
            Self::read_shader_code(memory_manager, None, mesh_ctx.address(), mesh_ctx.size());
        shaders[mesh_stage_idx + 1] = Some(CachedShaderStage::new(
            Some(mesh_prog.info.clone()),
            code,
            Some(cb1_data),
        ));

        let mesh_src = ShaderSource {
            code: mesh_prog.code.clone(),
            binary_code: mesh_prog.binary_code.clone(),
            stage: ShaderStage::Compute,
            language: mesh_prog.language,
        };
        let mesh_info = ShaderInfoBuilder::build_for_vertex_as_compute(
            capabilities.clone(),
            &mesh_prog.info,
            false,
            false,
        );
        let mesh_host = Arc::new(
            self.context
                .renderer()
                .create_program(&[mesh_src], mesh_info),
        ) as Arc<dyn Program>;
        let mesh_as_compute = ShaderAsCompute::new(
            mesh_host,
            mesh_prog.info,
            ResourceReservations::new(false, true),
        );

        // 3. Passthrough VS + optional Fragment shader (graphics program).
        let passthrough_vs = mesh_ctx.generate_mesh_passthrough_vs(&record);
        drop(mesh_ctx);

        let mut shader_sources: Vec<ShaderSource> = Vec::with_capacity(2);
        let mut info_builder = ShaderInfoBuilder::new(capabilities.clone(), false, true);
        shader_sources.push(Self::create_shader_source(&passthrough_vs));
        info_builder.add_stage_info(&passthrough_vs.info, false);

        if key.frag_va != 0 {
            let fs_acc = GpuAccessor::new_graphics(
                capabilities.clone(),
                Arc::clone(&buffer_manager),
                Arc::clone(memory_manager),
                shared_accessor_state.clone(),
                4,
                false,
            );
            let mut fs_ctx =
                Self::decode_graphics_shader(Box::new(fs_acc), api, base_flags, key.frag_va);
            let fs_prog = fs_ctx.translate(false);
            let cb1_addr = buffer_manager.get_graphics_uniform_buffer_address(4, 1);
            let cb1_data = Self::read_cb1_data(memory_manager, cb1_addr, fs_ctx.cb1_data_size());
            let code =
                Self::read_shader_code(memory_manager, None, fs_ctx.address(), fs_ctx.size());
            shaders[5] = Some(CachedShaderStage::new(
                Some(fs_prog.info.clone()),
                code,
                Some(cb1_data),
            ));
            shader_sources.push(Self::create_shader_source(&fs_prog));
            info_builder.add_stage_info(&fs_prog.info, false);
        }

        drop(shared_accessor_state);
        let spec_state = Arc::try_unwrap(spec_state_arc)
            .expect("mesh spec state still shared")
            .into_inner();

        let host_program = Arc::new(
            self.context
                .renderer()
                .create_program(&shader_sources, info_builder.build(pipeline, false)),
        ) as Arc<dyn Program>;

        if std::env::var_os("RYUJINX_GTS_TRACE").is_some() {
            let cbm = [
                cb_use_mask_provider(false, 0),
                cb_use_mask_provider(false, 1),
                cb_use_mask_provider(false, 2),
                cb_use_mask_provider(false, 3),
                cb_use_mask_provider(false, 4),
            ];
            eprintln!(
                "[ampere-mesh] task={:#x} mesh={:#x} gs_sph={:#x} fs={:#x} regs=({:#x},{:#x},{:#x}) topo={out_topology:?} max_v={max_vertices} max_p={max_primitives} thr=({task_threads},{mesh_threads}) comps=({},{}) rec_w={} smem=({},{}) cbm={cbm:#x?}",
                key.task_va,
                key.mesh_va,
                key.gs_sph_va,
                key.frag_va,
                key.mesh_shader_a,
                key.mesh_shader_b,
                key.mesh_init_shader,
                vertex_comps.len(),
                prim_comps.len(),
                record.record_words,
                task_smem_total,
                mesh_layout.total_smem_bytes,
            );
        }

        let ampere_mesh = AmpereMeshProgram {
            task_as_compute,
            mesh_as_compute,
            out_topology,
            max_vertices,
            max_primitives,
            indices_per_prim,
            record_words: record.record_words,
            payload_stride_words,
            clip_distances_written: record.clip_distances_written,
            uses_rt_layer: record.uses_rt_layer,
        };

        let cached = Arc::new(CachedShaderProgram::with_ampere_mesh(
            host_program,
            ampere_mesh,
            spec_state,
            shaders,
        ));
        self.mesh_programs
            .entry(key)
            .or_default()
            .push(Arc::clone(&cached));
        cached
    }

    // -----------------------------------------------------------------------
    // Static helpers: shader conversion checks
    // -----------------------------------------------------------------------

    /// Checks if a vertex shader should be converted to compute due to host limitations.
    #[must_use]
    pub const fn should_convert_vertex_to_compute(
        capabilities: &Capabilities,
        vertex_has_store: bool,
        geometry_has_store: bool,
        has_geometry_shader: bool,
    ) -> bool {
        if !capabilities.supports_vertex_store_and_atomics && vertex_has_store {
            return true;
        }
        has_geometry_shader
            && Self::should_convert_geometry_to_compute(capabilities, geometry_has_store)
    }

    /// Checks if a geometry shader should be converted to compute due to host limitations.
    #[must_use]
    pub const fn should_convert_geometry_to_compute(
        capabilities: &Capabilities,
        geometry_has_store: bool,
    ) -> bool {
        (!capabilities.supports_vertex_store_and_atomics && geometry_has_store)
            || !capabilities.supports_geometry_shader
    }

    /// Checks if any VTG stage might need compute conversion based on host capabilities.
    #[must_use]
    pub const fn may_convert_vtg_to_compute(capabilities: &Capabilities) -> bool {
        !capabilities.supports_vertex_store_and_atomics || !capabilities.supports_geometry_shader
    }

    // -----------------------------------------------------------------------
    // Shader decode helpers
    // -----------------------------------------------------------------------

    /// Reads constant buffer 1 data accessed during decoding (e.g. BRX jump
    /// tables) from physical memory, returning an empty buffer if unmapped or
    /// zero-sized (mirrors C# `ShaderCache.ReadArray`).
    fn read_cb1_data(memory_manager: &MemoryManager, address: u64, size: i32) -> Vec<u8> {
        if size <= 0 {
            return Vec::new();
        }
        if address == PTE_UNMAPPED {
            return vec![0u8; size as usize];
        }
        memory_manager
            .physical()
            .get_span(address, size as usize, false)
    }

    /// Slices the guest shader binary to the decoded shader size (mirrors C#
    /// `memoryManager.GetSpan(context.Address, context.Size).ToArray()`).
    fn read_shader_code(
        memory_manager: &MemoryManager,
        code_accessor: Option<&ShaderCodeAccessor<'_>>,
        address: u64,
        size: i32,
    ) -> Option<Vec<u8>> {
        if size > 0 {
            let len = size as usize;
            if let Some(acc) = code_accessor {
                let span = acc.get_span(0, len);
                if span.len() >= len {
                    return Some(span.into_owned());
                }
            }
            return Some(memory_manager.get_span_mapped(address, len, false));
        }
        code_accessor.map(|a| a.data().to_vec())
    }

    /// Decodes a compute shader into a translator context.
    #[must_use]
    pub fn decode_compute_shader(
        gpu_accessor: Box<dyn GpuAccessorTrait>,
        api: TargetApi,
        gpu_va: u64,
        is_ampere: bool,
    ) -> TranslatorContext {
        let flags = if is_ampere {
            DEFAULT_FLAGS | TranslationFlags::COMPUTE | TranslationFlags::AMPERE
        } else {
            DEFAULT_FLAGS | TranslationFlags::COMPUTE
        };
        let options = Self::create_translation_options(api, flags);
        translator::create_context(gpu_va, gpu_accessor, options)
    }

    /// Decodes a graphics shader into a translator context.
    #[must_use]
    pub fn decode_graphics_shader(
        gpu_accessor: Box<dyn GpuAccessorTrait>,
        api: TargetApi,
        flags: TranslationFlags,
        gpu_va: u64,
    ) -> TranslatorContext {
        let options = Self::create_translation_options(api, flags);
        translator::create_context(gpu_va, gpu_accessor, options)
    }

    /// Creates a shader source from a translated shader program.
    #[must_use]
    pub fn create_shader_source(program: &ShaderProgram) -> ShaderSource {
        ShaderSource {
            code: program.code.clone(),
            binary_code: program.binary_code.clone(),
            stage: program.info.stage,
            language: program.language,
        }
    }

    /// Creates shader translation options for the given API and flags.
    fn create_translation_options(api: TargetApi, flags: TranslationFlags) -> TranslationOptions {
        let lang = if api == TargetApi::Vulkan {
            TargetLanguage::Spirv
        } else {
            TargetLanguage::Glsl
        };

        let shader_api = match api {
            TargetApi::OpenGl => enums::TargetApi::OpenGl,
            TargetApi::Vulkan => enums::TargetApi::Vulkan,
        };

        TranslationOptions {
            target_language: lang,
            target_api: shader_api,
            flags,
        }
    }

    // -----------------------------------------------------------------------
    // Enqueue for save
    // -----------------------------------------------------------------------

    /// Enqueues a program for background saving to disk cache.
    fn enqueue_program_to_save(
        &mut self,
        program: &CachedShaderProgram,
        host_program: Arc<dyn Program>,
        sources: &[ShaderSource],
    ) {
        if self.disk_cache_host_storage.cache_enabled() {
            let binary_code = if self.context.capabilities().api == TargetApi::Vulkan {
                Some(pack_shader_binaries(sources))
            } else {
                None
            };

            // Clone the saveable data from the program.
            let shaders: Vec<Option<CachedShaderStage>> = program
                .shaders
                .iter()
                .map(|s| {
                    s.as_ref().map(|stage| {
                        CachedShaderStage::new(
                            stage.info.clone(),
                            stage.code.clone(),
                            stage.cb1_data.clone(),
                        )
                    })
                })
                .collect();

            self.programs_to_save_queue.push_back(ProgramToSave {
                shaders,
                specialization_state: program.specialization_state.clone(),
                host_program,
                binary_code,
            });
            // Persist completed programs incrementally so long pre-Frame-1 shader
            // warmups (e.g. Unity titles) stream to disk instead of waiting for present().
            self.process_shader_cache_queue();
        }
    }

    // -----------------------------------------------------------------------
    // Shader equality checks
    // -----------------------------------------------------------------------

    /// Checks if cached graphics shaders match the current state.
    fn is_graphics_shader_equal(
        capabilities: &Capabilities,
        pool_state: &GpuChannelPoolState,
        graphics_state: &GpuChannelGraphicsState,
        cached: &CachedShaderProgram,
        may_convert_vtg_to_compute: bool,
        cb_use_mask_provider: &dyn Fn(bool, usize) -> u32,
    ) -> bool {
        let vertex_as_compute = cached.vertex_as_compute.is_some();
        let uses_draw_parameters = cached
            .shaders
            .get(1)
            .and_then(|s| s.as_ref())
            .and_then(|s| s.info.as_ref())
            .is_some_and(|info| info.uses_draw_parameters);

        cached.specialization_state.matches_graphics(
            capabilities,
            pool_state,
            graphics_state,
            vertex_as_compute,
            uses_draw_parameters,
            true,
            may_convert_vtg_to_compute,
            cb_use_mask_provider,
        )
    }

    /// Inserts a variant at the front (MRU) of a per-address bucket if not
    /// already present by pointer identity.
    fn insert_unique_variant(
        variants: &mut Vec<Arc<CachedShaderProgram>>,
        program: Arc<CachedShaderProgram>,
    ) {
        if let Some(idx) = variants.iter().position(|p| Arc::ptr_eq(p, &program)) {
            if idx != 0 {
                variants.swap(0, idx);
            }
            return;
        }
        variants.push(program);
        let last = variants.len() - 1;
        if last != 0 {
            variants.swap(0, last);
        }
    }

    /// Checks if the code of a cached shader stage matches the code accessor.
    fn is_code_equal(
        shader: &Option<CachedShaderStage>,
        accessor: &ShaderCodeAccessor<'_>,
    ) -> bool {
        match shader {
            None => true,
            Some(stage) => {
                if let Some(ref code) = stage.code {
                    accessor.get_span(0, code.len()).as_ref() == code.as_slice()
                } else {
                    true
                }
            }
        }
    }

    // -----------------------------------------------------------------------
    // Stage conversion removed -- ShaderStage and TargetLanguage are now
    // the same type in both shader and GAL crates (re-exported from GAL).

    // -----------------------------------------------------------------------
    // Accessors
    // -----------------------------------------------------------------------

    /// Returns all graphics cache programs.
    #[must_use]
    pub fn graphics_programs(&self) -> Vec<Arc<CachedShaderProgram>> {
        let cache = self.graphics_shader_cache.lock();
        cache.get_programs().cloned().collect()
    }

    /// Returns all compute cache programs.
    #[must_use]
    pub fn compute_programs(&self) -> Vec<Arc<CachedShaderProgram>> {
        let cache = self.compute_shader_cache.lock();
        cache.get_programs().to_vec()
    }
}

impl<R: Renderer> ShaderCache<R> {
    /// Stops handing compute pipelines to the backend for background pre-warming
    /// and waits up to `250 ms` for the thread doing so, detaching it if it is
    /// stuck.
    ///
    /// The backend may still be compiling what it already got. That does not hold
    /// up `flush_caches`: while a compute pipeline is being compiled, the Vulkan
    /// backend saves `vulkan_pso.bin` without the cache that compile is using. It
    /// drops the rest of its queue together with the renderer.
    pub fn stop_background_prewarm(&mut self) {
        const STOP_TIMEOUT: Duration = Duration::from_millis(250);
        self.bg_prewarm_cancel.store(true, Ordering::Release);
        let Some(handle) = self.bg_prewarm_worker.take() else {
            return;
        };
        let (lock, cvar) = &*self.bg_prewarm_done;
        let mut done = lock.lock();
        if !*done {
            let _ = cvar.wait_for(&mut done, STOP_TIMEOUT);
        }
        let finished = *done;
        drop(done);
        if finished {
            let _ = handle.join();
        }
    }
}

impl<R: Renderer> Drop for ShaderCache<R> {
    fn drop(&mut self) {
        self.stop_background_prewarm();
        // Flush any remaining compiled programs to the background writer before
        // shutting it down so newly translated shaders survive short runs too.
        while let Some(program_to_save) = self.programs_to_save_queue.pop_front() {
            let result = program_to_save.host_program.check_program_link(false);
            if result == ProgramLinkStatus::Success {
                let binary = program_to_save
                    .binary_code
                    .unwrap_or_else(|| program_to_save.host_program.get_binary());
                if let Some(ref writer) = self.cache_writer {
                    let cached = CachedShaderProgram::new(
                        Arc::clone(&program_to_save.host_program),
                        program_to_save.specialization_state,
                        program_to_save.shaders,
                    );
                    writer.add_shader(cached, binary);
                }
            }
        }
        // Drop the cache writer first (waits for pending writes).
        self.cache_writer.take();
    }
}

// ===========================================================================
// Standalone helpers
// ===========================================================================

/// Converts a GAL `ShaderStage` to the internal stage index (0-based).
#[allow(dead_code)]
pub const fn stage_to_stage_index(stage: ryujinx_graphics_gal::ShaderStage) -> usize {
    match stage {
        ryujinx_graphics_gal::ShaderStage::TessellationControl => 1,
        ryujinx_graphics_gal::ShaderStage::TessellationEvaluation => 2,
        ryujinx_graphics_gal::ShaderStage::Geometry => 3,
        ryujinx_graphics_gal::ShaderStage::Fragment => 4,
        _ => 0,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ryujinx_graphics_gal::BackendRenderer;

    fn default_capabilities() -> Capabilities {
        Capabilities {
            supports_vertex_store_and_atomics: true,
            supports_geometry_shader: true,
            supports_layer_vertex_tessellation: true,
            ..Capabilities::default()
        }
    }

    fn limited_capabilities() -> Capabilities {
        Capabilities {
            supports_vertex_store_and_atomics: false,
            supports_geometry_shader: false,
            supports_layer_vertex_tessellation: false,
            ..Capabilities::default()
        }
    }

    /// Mock renderer for type parameter usage.
    struct MockRenderer;

    impl BackendRenderer for MockRenderer {
        type Pipeline = MockPipeline;
        type Window = MockWindow;
        type Texture = MockTexture;
        type Program = MockProgram;
        type Sampler = MockSampler;
        type CounterEvent = MockCounterEvent;
        type ImageArray = MockImageArray;
        type TextureArray = MockTextureArray;
        type InterruptAction = dyn Fn(Box<dyn FnOnce() + Send>) + Send + Sync;

        fn prefer_threading(&self) -> bool {
            false
        }
        fn pipeline(&self) -> &Self::Pipeline {
            &MockPipeline
        }
        fn window(&self) -> &Self::Window {
            &MockWindow
        }
        fn program_count(&self) -> u32 {
            0
        }
        fn initialize(&mut self, _log_level: ryujinx_graphics_gal::GraphicsDebugLevel) {}
        fn background_context_action(
            &self,
            action: Box<dyn FnOnce() + Send>,
            _always_background: bool,
        ) {
            action();
        }
        fn create_buffer(
            &self,
            _size: i32,
            _access: ryujinx_graphics_gal::BufferAccess,
        ) -> ryujinx_graphics_gal::BufferHandle {
            ryujinx_graphics_gal::BufferHandle::NULL
        }
        fn create_buffer_from_host(
            &self,
            _pointer: *const u8,
            _size: i32,
        ) -> ryujinx_graphics_gal::BufferHandle {
            ryujinx_graphics_gal::BufferHandle::NULL
        }
        fn create_buffer_sparse(
            &self,
            _storage_buffers: &[ryujinx_graphics_gal::BufferRange],
        ) -> ryujinx_graphics_gal::BufferHandle {
            ryujinx_graphics_gal::BufferHandle::NULL
        }
        fn create_image_array(&self, _size: i32, _is_buffer: bool) -> Self::ImageArray {
            MockImageArray
        }
        fn create_program(
            &self,
            _shaders: &[ShaderSource],
            _info: ryujinx_graphics_gal::ShaderInfo,
        ) -> Self::Program {
            MockProgram
        }
        fn create_sampler(&self, _info: ryujinx_graphics_gal::SamplerCreateInfo) -> Self::Sampler {
            MockSampler
        }
        fn create_texture(&self, _info: ryujinx_graphics_gal::TextureCreateInfo) -> Self::Texture {
            MockTexture
        }
        fn create_texture_array(&self, _size: i32, _is_buffer: bool) -> Self::TextureArray {
            MockTextureArray
        }
        fn prepare_host_mapping(&self, _address: usize, _size: u64) -> bool {
            false
        }
        fn create_sync(&self, _id: u64, _strict: bool) {}
        fn delete_buffer(&self, _buffer: ryujinx_graphics_gal::BufferHandle) {}
        fn get_buffer_data(
            &self,
            _buffer: ryujinx_graphics_gal::BufferHandle,
            _offset: i32,
            _size: i32,
        ) -> Vec<u8> {
            Vec::new()
        }
        fn get_capabilities(&self) -> Capabilities {
            default_capabilities()
        }
        fn get_current_sync(&self) -> u64 {
            0
        }
        fn get_hardware_info(&self) -> ryujinx_graphics_gal::HardwareInfo {
            ryujinx_graphics_gal::HardwareInfo {
                gpu_vendor: String::new(),
                gpu_model: String::new(),
                gpu_driver: String::new(),
            }
        }
        fn load_program_binary(
            &self,
            _program_binary: &[u8],
            _has_fragment_shader: bool,
            _info: ryujinx_graphics_gal::ShaderInfo,
        ) -> Self::Program {
            MockProgram
        }
        fn set_buffer_data(
            &self,
            _buffer: ryujinx_graphics_gal::BufferHandle,
            _offset: i32,
            _data: &[u8],
        ) {
        }
        fn update_counters(&self) {}
        fn pre_frame(&self) {}
        fn report_counter(
            &self,
            _counter_type: ryujinx_graphics_gal::CounterType,
            _divisor: f32,
            _host_reserved: bool,
        ) -> Self::CounterEvent {
            MockCounterEvent
        }
        fn reset_counter(&self, _counter_type: ryujinx_graphics_gal::CounterType) {}
        fn wait_sync(&self, _id: u64) {}
        fn set_interrupt_action(&self, _action: Box<Self::InterruptAction>) {}
        fn screenshot(&self) -> Option<ryujinx_graphics_gal::ScreenCaptureImageInfo> {
            None
        }
    }

    struct MockPipeline;
    struct MockWindow;
    struct MockTexture;
    struct MockProgram;
    struct MockSampler;
    struct MockCounterEvent;
    struct MockImageArray;
    struct MockTextureArray;

    impl ryujinx_graphics_gal::Program for MockProgram {
        fn check_program_link(&self, _blocking: bool) -> ProgramLinkStatus {
            ProgramLinkStatus::Success
        }
        fn get_binary(&self) -> Vec<u8> {
            Vec::new()
        }
        fn as_any(&self) -> &dyn core::any::Any {
            self
        }
    }
    impl ryujinx_graphics_gal::Pipeline for MockPipeline {
        type Program = MockProgram;
        type Texture = MockTexture;
        type Sampler = MockSampler;
        type CounterEvent = MockCounterEvent;
        type ImageArray = MockImageArray;
        type TextureArray = MockTextureArray;

        fn barrier(&self) {}
        fn begin_transform_feedback(&self, _topology: ryujinx_graphics_gal::PrimitiveTopology) {}
        fn clear_buffer(
            &self,
            _dest: ryujinx_graphics_gal::BufferHandle,
            _offset: i32,
            _size: i32,
            _value: u32,
        ) {
        }
        fn clear_render_target_color(
            &self,
            _index: i32,
            _layer: i32,
            _layer_count: i32,
            _component_mask: u32,
            _color: ryujinx_graphics_gal::ColorF,
        ) {
        }
        fn clear_render_target_depth_stencil(
            &self,
            _layer: i32,
            _layer_count: i32,
            _depth_value: f32,
            _depth_mask: bool,
            _stencil_value: i32,
            _stencil_mask: i32,
        ) {
        }
        fn command_buffer_barrier(&self) {}
        fn copy_buffer(
            &self,
            _src: ryujinx_graphics_gal::BufferHandle,
            _dst: ryujinx_graphics_gal::BufferHandle,
            _src_offset: i32,
            _dst_offset: i32,
            _size: i32,
        ) {
        }
        fn dispatch_compute(&self, _groups_x: i32, _groups_y: i32, _groups_z: i32) {}
        fn draw(
            &self,
            _count: i32,
            _instance_count: i32,
            _first_vertex: i32,
            _first_instance: i32,
        ) {
        }
        fn draw_indexed(
            &self,
            _count: i32,
            _instance_count: i32,
            _first_index: i32,
            _first_vertex: i32,
            _first_instance: i32,
        ) {
        }
        fn draw_indexed_indirect(&self, _indirect_buffer: ryujinx_graphics_gal::BufferRange) {}
        fn draw_indexed_indirect_count(
            &self,
            _indirect_buffer: ryujinx_graphics_gal::BufferRange,
            _parameter_buffer: ryujinx_graphics_gal::BufferRange,
            _max_draw_count: i32,
            _stride: i32,
        ) {
        }
        fn draw_indirect(&self, _indirect_buffer: ryujinx_graphics_gal::BufferRange) {}
        fn draw_indirect_count(
            &self,
            _indirect_buffer: ryujinx_graphics_gal::BufferRange,
            _parameter_buffer: ryujinx_graphics_gal::BufferRange,
            _max_draw_count: i32,
            _stride: i32,
        ) {
        }
        fn draw_texture(
            &self,
            _texture: &Self::Texture,
            _sampler: &Self::Sampler,
            _src_region: ryujinx_graphics_gal::Extents2DF,
            _dst_region: ryujinx_graphics_gal::Extents2DF,
        ) {
        }
        fn end_transform_feedback(&self) {}
        fn set_alpha_test(
            &self,
            _enable: bool,
            _reference: f32,
            _op: ryujinx_graphics_gal::CompareOp,
        ) {
        }
        fn set_blend_state_advanced(&self, _blend: ryujinx_graphics_gal::AdvancedBlendDescriptor) {}
        fn set_blend_state(&self, _index: i32, _blend: ryujinx_graphics_gal::BlendDescriptor) {}
        fn set_depth_bias(
            &self,
            _enables: ryujinx_graphics_gal::PolygonModeMask,
            _factor: f32,
            _units: f32,
            _clamp: f32,
        ) {
        }
        fn set_depth_clamp(&self, _clamp: bool) {}
        fn set_depth_mode(&self, _mode: ryujinx_graphics_gal::DepthMode) {}
        fn set_depth_test(&self, _test: ryujinx_graphics_gal::DepthTestDescriptor) {}
        fn set_face_culling(&self, _enable: bool, _face: ryujinx_graphics_gal::Face) {}
        fn set_front_face(&self, _front_face: ryujinx_graphics_gal::FrontFace) {}
        fn set_index_buffer(
            &self,
            _buffer: ryujinx_graphics_gal::BufferRange,
            _index_type: ryujinx_graphics_gal::IndexType,
        ) {
        }
        fn set_image(
            &self,
            _stage: ryujinx_graphics_gal::ShaderStage,
            _binding: i32,
            _texture: &Self::Texture,
        ) {
        }
        fn set_image_array(
            &self,
            _stage: ryujinx_graphics_gal::ShaderStage,
            _binding: i32,
            _array: &Self::ImageArray,
        ) {
        }
        fn set_image_array_separate(
            &self,
            _stage: ryujinx_graphics_gal::ShaderStage,
            _set_index: i32,
            _array: &Self::ImageArray,
        ) {
        }
        fn set_line_parameters(&self, _width: f32, _smooth: bool) {}
        fn set_logic_op_state(&self, _enable: bool, _op: ryujinx_graphics_gal::LogicalOp) {}
        fn set_multisample_state(&self, _state: ryujinx_graphics_gal::MultisampleDescriptor) {}
        fn set_patch_parameters(
            &self,
            _vertices: i32,
            _default_outer_level: &[f32],
            _default_inner_level: &[f32],
        ) {
        }
        fn set_point_parameters(
            &self,
            _size: f32,
            _is_program_point_size: bool,
            _enable_point_sprite: bool,
            _origin: ryujinx_graphics_gal::Origin,
        ) {
        }
        fn set_polygon_mode(
            &self,
            _front_mode: ryujinx_graphics_gal::PolygonMode,
            _back_mode: ryujinx_graphics_gal::PolygonMode,
        ) {
        }
        fn set_primitive_restart(&self, _enable: bool, _index: i32) {}
        fn set_primitive_topology(&self, _topology: ryujinx_graphics_gal::PrimitiveTopology) {}
        fn set_program(&self, _program: &Self::Program) {}
        fn set_rasterizer_discard(&self, _discard: bool) {}
        fn set_render_target_color_masks(&self, _masks: &[u32]) {}
        fn set_render_targets(
            &self,
            _colors: &[Option<&Self::Texture>],
            _depth_stencil: Option<&Self::Texture>,
        ) {
        }
        fn set_scissors(&self, _regions: &[ryujinx_graphics_gal::Rectangle<i32>]) {}
        fn set_stencil_test(&self, _test: ryujinx_graphics_gal::StencilTestDescriptor) {}
        fn set_storage_buffers(&self, _buffers: &[ryujinx_graphics_gal::BufferAssignment]) {}
        fn set_texture_and_sampler(
            &self,
            _stage: ryujinx_graphics_gal::ShaderStage,
            _binding: i32,
            _texture: &Self::Texture,
            _sampler: Option<&Self::Sampler>,
        ) {
        }
        fn set_texture_array(
            &self,
            _stage: ryujinx_graphics_gal::ShaderStage,
            _binding: i32,
            _array: &Self::TextureArray,
        ) {
        }
        fn set_texture_array_separate(
            &self,
            _stage: ryujinx_graphics_gal::ShaderStage,
            _set_index: i32,
            _array: &Self::TextureArray,
        ) {
        }
        fn set_transform_feedback_buffers(&self, _buffers: &[ryujinx_graphics_gal::BufferRange]) {}
        fn set_uniform_buffers(&self, _buffers: &[ryujinx_graphics_gal::BufferAssignment]) {}
        fn set_user_clip_distance(&self, _index: i32, _enable_clip: bool) {}
        fn set_vertex_attribs(&self, _attribs: &[ryujinx_graphics_gal::VertexAttribDescriptor]) {}
        fn set_vertex_buffers(&self, _buffers: &[ryujinx_graphics_gal::VertexBufferDescriptor]) {}
        fn set_viewports(&self, _viewports: &[ryujinx_graphics_gal::Viewport]) {}
        fn texture_barrier(&self) {}
        fn texture_barrier_tiled(&self) {}
        fn try_host_conditional_rendering_value(
            &self,
            _value: &Self::CounterEvent,
            _compare: u64,
            _is_equal: bool,
        ) -> bool {
            false
        }
        fn try_host_conditional_rendering_event(
            &self,
            _value: &Self::CounterEvent,
            _compare: &Self::CounterEvent,
            _is_equal: bool,
        ) -> bool {
            false
        }
        fn end_host_conditional_rendering(&self) {}
    }
    impl ryujinx_graphics_gal::Window for MockWindow {
        type Texture = MockTexture;

        fn present(
            &self,
            _texture: &Self::Texture,
            _crop: ryujinx_graphics_gal::ImageCrop,
            _swap_buffers: Box<dyn FnOnce() + Send>,
        ) {
        }
        fn set_size(&self, _width: i32, _height: i32) {}
        fn change_vsync_mode(&self, _mode: ryujinx_graphics_gal::VSyncMode) {}
        fn set_anti_aliasing(&self, _effect: ryujinx_graphics_gal::AntiAliasing) {}
        fn set_scaling_filter(&self, _filter: ryujinx_graphics_gal::ScalingFilter) {}
        fn set_scaling_filter_level(&self, _level: f32) {}
        fn set_color_space_passthrough(&self, _enabled: bool) {}
    }
    impl ryujinx_graphics_gal::Texture for MockTexture {
        fn width(&self) -> i32 {
            0
        }
        fn height(&self) -> i32 {
            0
        }
        fn copy_to(&self, _dest: &Self, _first_layer: i32, _first_level: i32) {}
        fn copy_to_layer(
            &self,
            _dest: &Self,
            _src_layer: i32,
            _dst_layer: i32,
            _src_level: i32,
            _dst_level: i32,
        ) {
        }
        fn copy_to_region(
            &self,
            _dest: &Self,
            _src_region: ryujinx_graphics_gal::Extents2D,
            _dst_region: ryujinx_graphics_gal::Extents2D,
            _linear_filter: bool,
        ) {
        }
        fn copy_to_buffer(
            &self,
            _range: ryujinx_graphics_gal::BufferRange,
            _layer: i32,
            _level: i32,
            _stride: i32,
        ) {
        }
        fn create_view(
            &self,
            _info: ryujinx_graphics_gal::TextureCreateInfo,
            _first_layer: i32,
            _first_level: i32,
        ) -> Self {
            Self
        }
        fn get_data(&self) -> Vec<u8> {
            Vec::new()
        }
        fn get_data_layer_level(&self, _layer: i32, _level: i32) -> Vec<u8> {
            Vec::new()
        }
        fn set_data(&self, _data: Vec<u8>) {}
        fn set_data_layer_level(&self, _data: Vec<u8>, _layer: i32, _level: i32) {}
        fn set_data_region(
            &self,
            _data: Vec<u8>,
            _layer: i32,
            _level: i32,
            _region: ryujinx_graphics_gal::Rectangle<i32>,
        ) {
        }
        fn set_storage(&self, _buffer: ryujinx_graphics_gal::BufferRange) {}
        fn release(&self) {}
    }
    impl ryujinx_graphics_gal::Sampler for MockSampler {}
    impl ryujinx_graphics_gal::CounterEvent for MockCounterEvent {
        fn invalid(&self) -> bool {
            false
        }
        fn set_invalid(&self, _value: bool) {}
        fn reserve_for_host_access(&self) -> bool {
            false
        }
        fn flush(&self) {}
        fn poll_result(&self) -> Option<u64> {
            None
        }
    }
    impl ryujinx_graphics_gal::ImageArray for MockImageArray {
        type Texture = MockTexture;
        fn set_images(&self, _index: i32, _images: &[&Self::Texture]) {}
    }
    impl ryujinx_graphics_gal::TextureArray for MockTextureArray {
        type Texture = MockTexture;
        type Sampler = MockSampler;
        fn set_samplers(&self, _index: i32, _samplers: &[&Self::Sampler]) {}
        fn set_textures(&self, _index: i32, _textures: &[&Self::Texture]) {}
    }

    // -----------------------------------------------------------------------
    // VTG conversion logic tests
    // -----------------------------------------------------------------------

    #[test]
    fn should_convert_vertex_no_store_no_geo() {
        let caps = default_capabilities();
        assert!(
            !ShaderCache::<MockRenderer>::should_convert_vertex_to_compute(
                &caps, false, false, false,
            )
        );
    }

    #[test]
    fn should_convert_vertex_with_store_no_atomics() {
        let mut caps = default_capabilities();
        caps.supports_vertex_store_and_atomics = false;
        assert!(
            ShaderCache::<MockRenderer>::should_convert_vertex_to_compute(
                &caps, true, false, false,
            )
        );
    }

    #[test]
    fn should_not_convert_vertex_with_store_and_atomics() {
        let caps = default_capabilities();
        assert!(
            !ShaderCache::<MockRenderer>::should_convert_vertex_to_compute(
                &caps, true, false, false,
            )
        );
    }

    #[test]
    fn should_convert_vertex_when_geometry_converts() {
        let mut caps = default_capabilities();
        caps.supports_geometry_shader = false;
        assert!(
            ShaderCache::<MockRenderer>::should_convert_vertex_to_compute(
                &caps, false, false, true,
            )
        );
    }

    #[test]
    fn should_convert_geometry_no_geo_support() {
        let mut caps = default_capabilities();
        caps.supports_geometry_shader = false;
        assert!(ShaderCache::<MockRenderer>::should_convert_geometry_to_compute(&caps, false,));
    }

    #[test]
    fn should_not_convert_geometry_full_support() {
        let caps = default_capabilities();
        assert!(!ShaderCache::<MockRenderer>::should_convert_geometry_to_compute(&caps, false,));
    }

    #[test]
    fn should_convert_geometry_has_store_no_atomics() {
        let mut caps = default_capabilities();
        caps.supports_vertex_store_and_atomics = false;
        assert!(ShaderCache::<MockRenderer>::should_convert_geometry_to_compute(&caps, true,));
    }

    #[test]
    fn may_convert_vtg_full_support() {
        let caps = default_capabilities();
        assert!(!ShaderCache::<MockRenderer>::may_convert_vtg_to_compute(
            &caps
        ));
    }

    #[test]
    fn may_convert_vtg_limited() {
        let caps = limited_capabilities();
        assert!(ShaderCache::<MockRenderer>::may_convert_vtg_to_compute(
            &caps
        ));
    }

    // -----------------------------------------------------------------------
    // Translation option tests
    // -----------------------------------------------------------------------

    #[test]
    fn create_translation_options_opengl() {
        let opts = ShaderCache::<MockRenderer>::create_translation_options(
            TargetApi::OpenGl,
            TranslationFlags::NONE,
        );
        assert_eq!(
            opts.target_language,
            ryujinx_graphics_shader::translation::target::TargetLanguage::Glsl
        );
    }

    #[test]
    fn create_translation_options_vulkan() {
        let opts = ShaderCache::<MockRenderer>::create_translation_options(
            TargetApi::Vulkan,
            TranslationFlags::COMPUTE,
        );
        assert_eq!(
            opts.target_language,
            ryujinx_graphics_shader::translation::target::TargetLanguage::Spirv
        );
    }

    // -----------------------------------------------------------------------
    // Shader source creation
    // -----------------------------------------------------------------------

    #[test]
    fn create_shader_source_from_program() {
        use ryujinx_graphics_shader::program::ShaderProgramInfo;
        let info = ShaderProgramInfo {
            stage: ryujinx_graphics_shader::enums::ShaderStage::Compute,
            ..ShaderProgramInfo::default()
        };
        let program = ShaderProgram {
            info,
            code: Some("void main() {}".to_string()),
            binary_code: None,
            language: ryujinx_graphics_shader::enums::TargetLanguage::Glsl,
        };
        let source = ShaderCache::<MockRenderer>::create_shader_source(&program);
        assert_eq!(source.stage, ryujinx_graphics_gal::ShaderStage::Compute);
        assert_eq!(source.language, TargetLanguage::Glsl);
        assert_eq!(source.code.as_deref(), Some("void main() {}"));
    }

    // -----------------------------------------------------------------------
    // Stage conversion
    // -----------------------------------------------------------------------

    #[test]
    fn stage_to_stage_index_mapping() {
        assert_eq!(
            stage_to_stage_index(ryujinx_graphics_gal::ShaderStage::Vertex),
            0
        );
        assert_eq!(
            stage_to_stage_index(ryujinx_graphics_gal::ShaderStage::TessellationControl),
            1
        );
        assert_eq!(
            stage_to_stage_index(ryujinx_graphics_gal::ShaderStage::TessellationEvaluation),
            2
        );
        assert_eq!(
            stage_to_stage_index(ryujinx_graphics_gal::ShaderStage::Geometry),
            3
        );
        assert_eq!(
            stage_to_stage_index(ryujinx_graphics_gal::ShaderStage::Fragment),
            4
        );
    }

    #[test]
    fn shader_stage_types_are_unified() {
        // After consolidation, shader crate re-exports GAL's ShaderStage.
        // Verify they are the same type by round-tripping through enums.
        let stage: ryujinx_graphics_shader::enums::ShaderStage =
            ryujinx_graphics_gal::ShaderStage::Compute;
        assert_eq!(stage, ryujinx_graphics_gal::ShaderStage::Compute);

        let lang: ryujinx_graphics_shader::enums::TargetLanguage =
            ryujinx_graphics_gal::TargetLanguage::Spirv;
        assert_eq!(lang, ryujinx_graphics_gal::TargetLanguage::Spirv);
    }

    // -----------------------------------------------------------------------
    // Code equality
    // -----------------------------------------------------------------------

    #[test]
    fn is_code_equal_none_shader() {
        let accessor = ShaderCodeAccessor::from_bytes(vec![1, 2, 3]);
        assert!(ShaderCache::<MockRenderer>::is_code_equal(&None, &accessor));
    }

    #[test]
    fn is_code_equal_matching() {
        let data = vec![0xDE, 0xAD, 0xBE, 0xEF];
        let stage = CachedShaderStage::new(None, Some(data.clone()), None);
        let accessor = ShaderCodeAccessor::from_bytes(data);
        assert!(ShaderCache::<MockRenderer>::is_code_equal(
            &Some(stage),
            &accessor
        ));
    }

    #[test]
    fn is_code_equal_mismatching() {
        let stage = CachedShaderStage::new(None, Some(vec![1, 2, 3]), None);
        let accessor = ShaderCodeAccessor::from_bytes(vec![4, 5, 6]);
        assert!(!ShaderCache::<MockRenderer>::is_code_equal(
            &Some(stage),
            &accessor
        ));
    }

    #[test]
    fn is_code_equal_prefix_matches_larger_mapped_buffer() {
        let code = vec![0xDE, 0xAD, 0xBE, 0xEF];
        let stage = CachedShaderStage::new(None, Some(code), None);
        // Simulate a guest GPU memory mapping larger than the shader itself.
        let accessor = ShaderCodeAccessor::from_bytes(vec![0xDE, 0xAD, 0xBE, 0xEF, 0x00, 0x11]);
        assert!(ShaderCache::<MockRenderer>::is_code_equal(
            &Some(stage),
            &accessor
        ));
    }

    #[test]
    fn is_code_equal_no_code_in_stage() {
        let stage = CachedShaderStage::new(None, None, None);
        let accessor = ShaderCodeAccessor::from_bytes(vec![1, 2]);
        assert!(ShaderCache::<MockRenderer>::is_code_equal(
            &Some(stage),
            &accessor
        ));
    }

    // -----------------------------------------------------------------------
    // Disk cache path
    // -----------------------------------------------------------------------

    #[test]
    fn disk_cache_host_storage_disabled_by_default() {
        let storage = DiskCacheHostStorage::new(None);
        assert!(!storage.cache_enabled());
    }

    #[test]
    fn stop_background_prewarm_is_bounded_on_slow_worker() {
        let ctx = Arc::new(GpuContext::new(
            MockRenderer,
            crate::graphics_config::GraphicsConfig::default(),
            ryujinx_common::configuration::DirtyHacks::default(),
        ));
        ctx.set_gpu_thread();
        let renderer = ctx.renderer_arc();
        let mut cache = ShaderCache::new(ctx, renderer);

        let done_signal = Arc::new((Mutex::new(false), Condvar::new()));
        let worker_done = Arc::clone(&done_signal);
        let h = std::thread::spawn(move || {
            // Simulate a multi-second driver shader compile in flight at exit.
            std::thread::sleep(Duration::from_secs(3));
            let (lock, cvar) = &*worker_done;
            *lock.lock() = true;
            cvar.notify_all();
        });
        cache.bg_prewarm_done = done_signal;
        cache.bg_prewarm_worker = Some(h);

        let t0 = std::time::Instant::now();
        cache.stop_background_prewarm();
        assert!(
            t0.elapsed() < Duration::from_secs(1),
            "stop_background_prewarm must detach cleanly instead of blocking exit on slow driver compiles"
        );
        assert!(cache.bg_prewarm_worker.is_none());
    }
}
