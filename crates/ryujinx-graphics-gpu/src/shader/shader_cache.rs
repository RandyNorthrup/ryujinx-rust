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

use std::collections::{HashMap, HashSet, VecDeque};
use std::hash::{BuildHasherDefault, Hash, Hasher};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc;
use std::sync::{Arc, Weak};
use std::time::{Duration, Instant};

use parking_lot::{Condvar, Mutex};

use tracing::warn;

use ryujinx_graphics_gal::{
    Capabilities, Program, ProgramLinkStatus, ProgramPipelineState, Renderer, ShaderInfo,
    ShaderSource, ShaderStage, TargetApi, TargetLanguage,
};
use ryujinx_graphics_shader::enums;
use ryujinx_graphics_shader::gpu_accessor::GpuAccessor as GpuAccessorTrait;
use ryujinx_graphics_shader::program::ShaderProgram;
use ryujinx_graphics_shader::translation::target::TranslationFlags;
use ryujinx_graphics_shader::translation::translation_options::TranslationOptions;
use ryujinx_graphics_shader::translation::translator;
use ryujinx_graphics_shader::translation::translator_context::TranslatorContext;
use ryujinx_memory::range::{AddressRange, MultiRange};
use ryujinx_memory::tracking::RegionHandle;

use crate::constants::{AMPERE_ROOT_TABLE_BYTES, TOTAL_GP_UNIFORM_BUFFERS};
use crate::gpu_context::GpuContext;
use crate::memory::memory_manager::PTE_UNMAPPED;
use crate::memory::{
    BufferManager, MemoryManager, PAGE_MASK, PAGE_SIZE, PhysicalMemoryOps, PteKind,
};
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

/// Default translation flags, also used to translate the guest code in the disk
/// cache.
///
/// Debug mode only skips the expression propagation of `ast_optimizer`. That has
/// to stay off, because it moves loads past the stores that follow them. See
/// `default_flags_keep_loads_before_later_stores`. Drivers optimize the SPIR-V
/// natively anyway.
pub(super) const DEFAULT_FLAGS: TranslationFlags = TranslationFlags::DEBUG_MODE;

/// Number of programs that may wait for the end of the frame to be passed on to
/// the disk cache writer.
const MAX_PROGRAMS_TO_SAVE: usize = 64;

/// Number of shader stages (Vertex, `TessControl`, `TessEval`, Geometry, Fragment).
const SHADER_STAGES: usize = 5;

/// Size in bytes of the header at the start of each graphics shader.
const SHADER_HEADER_SIZE: i32 = 0x50;

/// Number of graphics programs that may wait for an async translation thread.
const ASYNC_GRAPHICS_QUEUE_CAPACITY: usize = 256;

/// How long shutdown waits for the programs that are being compiled right then.
const ASYNC_GRAPHICS_STOP_TIMEOUT: Duration = Duration::from_secs(5);

/// Number of programs at the same addresses from which on new ones are compiled
/// synchronously. State that keeps changing, such as an animated alpha test
/// reference, needs a new program every frame. Nothing would ever be drawn if
/// those draws were skipped.
const MAX_ASYNC_GRAPHICS_VARIANTS: usize = 8;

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

impl ProgramToSave {
    /// Copies what has to be saved of `program`, which was compiled from `sources`.
    #[cfg(test)]
    fn new(program: &CachedShaderProgram, sources: &[ShaderSource], api: TargetApi) -> Self {
        let shaders = program
            .shaders
            .iter()
            .map(|s| {
                s.as_ref().map(|stage| {
                    CachedShaderStage::new_shared(
                        stage.info.clone(),
                        stage.code.clone(),
                        stage.cb1_data.clone(),
                    )
                })
            })
            .collect();

        Self {
            shaders,
            specialization_state: program.specialization_state.clone(),
            host_program: Arc::clone(&program.host_program),
            binary_code: (api == TargetApi::Vulkan).then(|| pack_shader_binaries(sources)),
        }
    }

    /// Builds a saveable snapshot by moving per-stage `cb1_data` out of `shaders`
    /// and sharing each stage's `Arc<[u8]>` code buffer, leaving `cb1_data = None`
    /// on the long-lived `CachedShaderProgram` stages.
    fn from_stages_taking_cb1(
        shaders: &mut [Option<CachedShaderStage>],
        specialization_state: &ShaderSpecializationState,
        host_program: &Arc<dyn Program>,
        sources: &[ShaderSource],
        api: TargetApi,
    ) -> Self {
        let save_shaders = shaders
            .iter_mut()
            .map(|s| {
                s.as_mut().map(|stage| {
                    CachedShaderStage::new_shared(
                        stage.info.clone(),
                        stage.code.clone(),
                        stage.cb1_data.take(),
                    )
                })
            })
            .collect();

        Self {
            shaders: save_shaders,
            specialization_state: specialization_state.clone(),
            host_program: Arc::clone(host_program),
            binary_code: (api == TargetApi::Vulkan).then(|| pack_shader_binaries(sources)),
        }
    }
}

/// State change callback type for shader cache loading progress.
pub type StateChangeCallback = dyn Fn(ShaderCacheState, i32, i32) + Send + Sync;

/// Fast hasher for the small keys of the shader lookup tables, which guests
/// cannot use to do more than slow themselves down.
#[derive(Default)]
struct FxHasher(u64);

impl FxHasher {
    const MULTIPLIER: u64 = 0x517c_c1b7_2722_0a95;

    const fn add(&mut self, word: u64) {
        self.0 = (self.0.rotate_left(5) ^ word).wrapping_mul(Self::MULTIPLIER);
    }
}

impl Hasher for FxHasher {
    fn finish(&self) -> u64 {
        // The multiplications only carry upwards, so the low bits, which pick the
        // bucket, would not depend on the high bits of the keys.
        self.0 ^ (self.0 >> 32)
    }

    fn write(&mut self, bytes: &[u8]) {
        for chunk in bytes.chunks(8) {
            let mut word = [0u8; 8];
            word[..chunk.len()].copy_from_slice(chunk);
            self.add(u64::from_le_bytes(word));
        }
    }

    fn write_u8(&mut self, value: u8) {
        self.add(u64::from(value));
    }

    fn write_u32(&mut self, value: u32) {
        self.add(u64::from(value));
    }

    fn write_u64(&mut self, value: u64) {
        self.add(value);
    }

    fn write_usize(&mut self, value: usize) {
        self.add(value as u64);
    }
}

// ---------------------------------------------------------------------------
// Graphics translation
// ---------------------------------------------------------------------------

/// Everything besides guest memory that the translation of a graphics program
/// depends on.
struct GraphicsTranslation {
    capabilities: Capabilities,
    pool_state: GpuChannelPoolState,
    graphics_state: GpuChannelGraphicsState,
    addresses: ShaderAddresses,
    sampler_pool_maximum_id: i32,
    pipeline: Option<ProgramPipelineState>,
    transform_feedback_descriptors: Option<Vec<TransformFeedbackDescriptor>>,
    /// Copy of the uniform buffer bindings.
    buffer_manager: Arc<BufferManager>,
    is_ampere: bool,
    ampere_root_table: Option<Arc<[u8; AMPERE_ROOT_TABLE_BYTES]>>,
}

/// A graphics program that was decoded but not translated.
struct DecodedGraphics {
    /// Vertex A, followed by the stages.
    translator_contexts: Vec<Option<TranslatorContext>>,
    accessor_state: GpuAccessorState,
    specialization_state: Arc<Mutex<ShaderSpecializationState>>,
}

/// A graphics program that only lacks its host program.
struct TranslatedGraphics {
    sources: Vec<ShaderSource>,
    info: ShaderInfo,
    vertex_as_compute: Option<ShaderAsCompute>,
    geometry_as_compute: Option<ShaderAsCompute>,
    specialization_state: ShaderSpecializationState,
    shaders: Vec<Option<CachedShaderStage>>,
}

/// Compiles `sources`, captures a saveable `ProgramToSave` (when `save` is
/// enabled and the program was not converted to compute), strips transient
/// `cb1_data` from long-lived stages, and completes the program.
fn create_graphics_program<R: Renderer>(
    renderer: &R,
    translated: TranslatedGraphics,
    save: bool,
    api: TargetApi,
) -> (Arc<CachedShaderProgram>, Option<ProgramToSave>)
where
    R::Program: 'static,
{
    let TranslatedGraphics {
        sources,
        info,
        vertex_as_compute,
        geometry_as_compute,
        specialization_state,
        mut shaders,
    } = translated;
    let host_program = Arc::new(renderer.create_program(&sources, info)) as Arc<dyn Program>;
    // Don't cache shaders that have been converted to compute.
    let to_save = (save && vertex_as_compute.is_none()).then(|| {
        ProgramToSave::from_stages_taking_cb1(
            &mut shaders,
            &specialization_state,
            &host_program,
            &sources,
            api,
        )
    });
    for stage in shaders.iter_mut().flatten() {
        stage.cb1_data = None;
    }
    let program = Arc::new(CachedShaderProgram::with_compute_variants(
        host_program,
        vertex_as_compute,
        geometry_as_compute,
        specialization_state,
        shaders,
    ));
    (program, to_save)
}

// ---------------------------------------------------------------------------
// Async graphics translation
// ---------------------------------------------------------------------------

/// A graphics program that is translated while the draws that need it are skipped.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
struct AsyncGraphicsKey {
    addresses: ShaderAddresses,
    /// Hash of the state that programs are specialized for.
    spec_hash: u64,
}

/// Work for an async translation thread.
struct AsyncGraphicsJob {
    key: AsyncGraphicsKey,
    input: GraphicsTranslation,
    memory: GraphicsMemorySnapshot,
}

/// Outcome of an [`AsyncGraphicsJob`].
struct AsyncGraphicsResult {
    key: AsyncGraphicsKey,
    /// `None` if the program has to be compiled synchronously after all.
    program: Option<AsyncGraphicsProgram>,
}

/// A program that was compiled by an async translation thread.
struct AsyncGraphicsProgram {
    program: Arc<CachedShaderProgram>,
    /// `None` if it does not belong into the disk cache.
    to_save: Option<ProgramToSave>,
}

/// Everything besides guest memory that the translation of an Ampere Task +
/// Mesh program depends on.
struct AmpereMeshTranslation {
    capabilities: Capabilities,
    pool_state: GpuChannelPoolState,
    graphics_state: GpuChannelGraphicsState,
    key: AmpereMeshKey,
    sampler_pool_maximum_id: i32,
    pipeline: Option<ProgramPipelineState>,
    /// Copy of the uniform buffer bindings.
    buffer_manager: Arc<BufferManager>,
    ampere_root_table: Option<Arc<[u8; AMPERE_ROOT_TABLE_BYTES]>>,
}

/// An Ampere Task + Mesh program that is translated while the draws that need
/// it are skipped.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
struct AsyncMeshKey {
    key: AmpereMeshKey,
    /// Hash of the state that programs are specialized for.
    spec_hash: u64,
}

/// Work for an async Ampere Task + Mesh translation thread.
struct AsyncMeshJob {
    key: AsyncMeshKey,
    input: AmpereMeshTranslation,
    memory: GraphicsMemorySnapshot,
}

/// Outcome of an [`AsyncMeshJob`].
struct AsyncMeshResult {
    key: AsyncMeshKey,
    /// `None` if the program has to be compiled synchronously after all.
    program: Option<Arc<CachedShaderProgram>>,
}

/// Unified work item dispatched on [`AsyncGraphicsPool`].
enum AsyncPoolJob {
    Graphics(AsyncGraphicsJob),
    AmpereMesh(AsyncMeshJob),
}

/// Guest memory that the translation of a graphics program can depend on.
///
/// The guest goes on while the program is being translated. It may reuse the
/// constant buffers that the texture handles come from, for example. Programs
/// are never checked against the textures they were translated for, so one that
/// was translated with the wrong ones would stay in use.
#[derive(Default)]
struct GraphicsMemorySnapshot {
    /// Copied memory by its start address, which is the real one for constant
    /// buffers and made up for what is read through GPU virtual addresses.
    regions: Vec<(u64, Arc<Vec<u8>>)>,
    /// `(address, GPU VA, size)` of the pages in `regions`.
    mappings: Vec<(u64, u64, u64)>,
    /// `(GPU VA, size)` of pages that were not copied.
    missing: Vec<(u64, u64)>,
}

impl GraphicsMemorySnapshot {
    /// Code copied per stage. The size of a shader is only known once it was decoded.
    const CODE_WINDOW: u64 = 128 * 1024;
    /// Range around the code windows where a read means that the window was too small.
    const CODE_GUARD: u64 = 1024 * 1024;
    /// Limit for all constant buffers together.
    const MAX_CONSTANT_BUFFER_BYTES: u64 = 4 * 1024 * 1024;
    const MAX_TEXTURE_POOL_BYTES: u64 = 4 * 1024 * 1024;
    /// End of the GPU virtual address space.
    const VA_END: u64 = 1 << 40;
    /// First made up address, beyond all guest memory.
    const FIRST_VIRTUAL_REGION: u64 = 1 << 52;
    /// Where the pages in `missing` are mapped. Nothing is ever copied there.
    const MISSING_REGION: u64 = 1 << 53;

    /// Copies the memory that translating `input` is expected to read, or returns
    /// `None` if there is no code.
    ///
    /// `texture_pool` is the pool copied last. It rarely changes, so programs that
    /// are waiting at the same time share it.
    fn capture(
        input: &GraphicsTranslation,
        memory_manager: &MemoryManager,
        texture_pool: &mut Option<Arc<Vec<u8>>>,
    ) -> Option<Self> {
        let addrs = input.addresses.as_array();
        Self::capture_for_code_addrs(
            &addrs,
            input.pool_state,
            &input.buffer_manager,
            memory_manager,
            texture_pool,
        )
    }

    /// Copies the memory that translating an Ampere Task + Mesh program is
    /// expected to read, or returns `None` if there is no code.
    fn capture_ampere_mesh(
        input: &AmpereMeshTranslation,
        memory_manager: &MemoryManager,
        texture_pool: &mut Option<Arc<Vec<u8>>>,
    ) -> Option<Self> {
        let addrs = [
            input.key.task_va,
            input.key.mesh_va,
            input.key.gs_sph_va,
            input.key.frag_va,
        ];
        Self::capture_for_code_addrs(
            &addrs,
            input.pool_state,
            &input.buffer_manager,
            memory_manager,
            texture_pool,
        )
    }

    fn capture_for_code_addrs(
        code_addrs: &[u64],
        pool_state: GpuChannelPoolState,
        buffer_manager: &BufferManager,
        memory_manager: &MemoryManager,
        texture_pool: &mut Option<Arc<Vec<u8>>>,
    ) -> Option<Self> {
        let mut snapshot = Self::default();

        // Stages are often close to each other.
        let mut windows: Vec<(u64, u64)> = code_addrs
            .iter()
            .copied()
            .filter(|&address| address != 0)
            .map(|address| {
                let start = address & !PAGE_MASK;
                (start, (start + Self::CODE_WINDOW).min(Self::VA_END))
            })
            .filter(|&(start, end)| start < end)
            .collect();
        windows.sort_unstable();
        windows.dedup_by(|next, previous| {
            let overlaps = next.0 <= previous.1;
            if overlaps {
                previous.1 = previous.1.max(next.1);
            }
            overlaps
        });
        for (start, end) in windows {
            let before = start.saturating_sub(Self::CODE_GUARD);
            let after = (end + Self::CODE_GUARD).min(Self::VA_END);
            snapshot.missing.push((before, start - before));
            snapshot.missing.push((end, after - end));
            // Like the translator, make sure that code the GPU wrote is up to date.
            let code = snapshot.map_copy(memory_manager, start, end, true);
            if code.is_empty() {
                return None;
            }
            snapshot.add_virtual_region(Arc::new(code));
        }

        let pool_va = pool_state.texture_pool_gpu_va;
        let pool_entries = u64::try_from(pool_state.texture_pool_maximum_id).map(|id| id + 1);
        if let (Ok(entries), true) = (pool_entries, pool_va != 0 && pool_va < Self::VA_END) {
            let start = pool_va & !PAGE_MASK;
            let end = ((pool_va + entries * 32 + PAGE_MASK) & !PAGE_MASK).min(Self::VA_END);
            let copy_end = end.min(start + Self::MAX_TEXTURE_POOL_BYTES);
            snapshot.missing.push((copy_end, end - copy_end));
            let data = snapshot.map_copy(memory_manager, start, copy_end, false);
            let data = match texture_pool {
                Some(last) if **last == data => Arc::clone(last),
                _ => Arc::clone(texture_pool.insert(Arc::new(data))),
            };
            snapshot.add_virtual_region(data);
        }

        snapshot.copy_constant_buffers(buffer_manager, memory_manager);
        snapshot
            .regions
            .sort_unstable_by_key(|&(address, _)| address);
        Some(snapshot)
    }

    /// Address of the next region that is read through GPU virtual addresses.
    fn next_virtual_region(&self) -> u64 {
        // The gap keeps reads across two regions from being merged into one.
        self.regions
            .last()
            .map_or(Self::FIRST_VIRTUAL_REGION, |(address, data)| {
                address + data.len() as u64 + PAGE_SIZE
            })
    }

    fn add_virtual_region(&mut self, data: Arc<Vec<u8>>) {
        self.regions.push((self.next_virtual_region(), data));
    }

    /// Copies the mapped pages of `start..end` and maps them to where they end up
    /// if the copy becomes the next region.
    fn map_copy(
        &mut self,
        memory_manager: &MemoryManager,
        start: u64,
        end: u64,
        tracked: bool,
    ) -> Vec<u8> {
        let region = self.next_virtual_region();
        let is_readable = |page: u64| {
            let address = memory_manager.translate(page);
            address != PTE_UNMAPPED && memory_manager.physical().is_mapped(address)
        };
        let mut data = Vec::new();
        let mut page = start;
        while page < end {
            let run_start = page;
            while page < end && is_readable(page) {
                page += PAGE_SIZE;
            }
            if page > run_start {
                let size = page - run_start;
                self.mappings
                    .push((region + data.len() as u64, run_start, size));
                data.extend(memory_manager.get_span(run_start, size as usize, tracked));
            } else {
                if memory_manager.is_mapped(page) {
                    self.missing.push((page, PAGE_SIZE));
                }
                page += PAGE_SIZE;
            }
        }
        data
    }

    /// Copies all bound graphics constant buffers, which are read through their
    /// physical addresses.
    fn copy_constant_buffers(
        &mut self,
        buffer_manager: &BufferManager,
        memory_manager: &MemoryManager,
    ) {
        let mut ranges: Vec<(u64, u64)> = Vec::new();
        for stage in 0..SHADER_STAGES {
            for index in 0..TOTAL_GP_UNIFORM_BUFFERS {
                let range = &buffer_manager
                    .get_uniform_buffer_bounds(false, stage, index)
                    .range;
                for i in 0..range.count() {
                    let sub_range = range.get_sub_range(i);
                    if sub_range.address() != PTE_UNMAPPED && sub_range.size() != 0 {
                        let start = sub_range.address();
                        ranges.push((start, start.saturating_add(sub_range.size())));
                    }
                }
            }
        }
        ranges.sort_unstable();
        ranges.dedup_by(|next, previous| {
            let overlaps = next.0 <= previous.1;
            if overlaps {
                previous.1 = previous.1.max(next.1);
            }
            overlaps
        });

        let physical = memory_manager.physical();
        let mut budget = Self::MAX_CONSTANT_BUFFER_BYTES;
        for (start, end) in ranges {
            let mut address = start;
            while address < end && budget != 0 {
                let run_start = address;
                let run_end = end.min(run_start.saturating_add(budget));
                while address < run_end && physical.is_mapped(address) {
                    address = ((address & !PAGE_MASK) + PAGE_SIZE).min(run_end);
                }
                if address > run_start {
                    let mut data = vec![0u8; (address - run_start) as usize];
                    physical.read(run_start, &mut data);
                    budget -= data.len() as u64;
                    self.regions.push((run_start, Arc::new(data)));
                } else {
                    address = (address & !PAGE_MASK) + PAGE_SIZE;
                }
            }
        }
    }

    /// Creates a memory manager for the copied memory. The returned flag is set
    /// once anything else is read through it.
    fn into_memory_manager(self) -> (Arc<MemoryManager>, Arc<AtomicBool>) {
        let incomplete = Arc::new(AtomicBool::new(false));
        let memory_manager = MemoryManager::new(Box::new(SnapshotMemory {
            regions: self.regions,
            incomplete: Arc::clone(&incomplete),
        }));
        for (va, size) in self.missing {
            memory_manager.map(Self::MISSING_REGION + va, va, size, PteKind::Pitch);
        }
        for (address, va, size) in self.mappings {
            memory_manager.map(address, va, size, PteKind::Pitch);
        }
        (Arc::new(memory_manager), incomplete)
    }
}

/// The memory behind the memory manager of a [`GraphicsMemorySnapshot`].
struct SnapshotMemory {
    /// Copied memory, sorted by address.
    regions: Vec<(u64, Arc<Vec<u8>>)>,
    /// Set when anything else is read.
    incomplete: Arc<AtomicBool>,
}

impl SnapshotMemory {
    fn find(&self, address: u64, size: usize) -> Option<&[u8]> {
        let index = self
            .regions
            .partition_point(|&(start, _)| start <= address)
            .checked_sub(1)?;
        let (start, data) = &self.regions[index];
        let offset = usize::try_from(address - start).ok()?;
        data.get(offset..offset.checked_add(size)?)
    }
}

impl PhysicalMemoryOps for SnapshotMemory {
    fn read(&self, pa: u64, data: &mut [u8]) {
        if let Some(copy) = self.find(pa, data.len()) {
            data.copy_from_slice(copy);
        } else {
            self.incomplete.store(true, Ordering::Relaxed);
            data.fill(0);
        }
    }

    fn read_tracked(&self, pa: u64, data: &mut [u8]) {
        self.read(pa, data);
    }

    fn get_span(&self, pa: u64, size: usize, _tracked: bool) -> Vec<u8> {
        let mut data = vec![0u8; size];
        self.read(pa, &mut data);
        data
    }

    fn write(&self, _pa: u64, _data: &[u8]) {}

    fn write_tracked_resource(&self, _pa: u64, _data: &[u8]) {}

    fn write_untracked(&self, _pa: u64, _data: &[u8]) {}

    fn write_with_redundancy_check(&self, _pa: u64, _data: &[u8]) -> bool {
        false
    }

    fn is_mapped(&self, pa: u64) -> bool {
        let is_mapped = self.find(pa, 1).is_some();
        if !is_mapped {
            self.incomplete.store(true, Ordering::Relaxed);
        }
        is_mapped
    }
}

/// Low-priority threads that translate and compile graphics programs.
struct AsyncGraphicsPool<J: Send + 'static = AsyncGraphicsJob> {
    /// `None` once the pool is stopping.
    jobs: Option<mpsc::SyncSender<J>>,
    cancel: Arc<AtomicBool>,
    /// Number of threads that did not exit yet.
    running: Arc<(Mutex<usize>, Condvar)>,
    workers: Vec<std::thread::JoinHandle<()>>,
}

impl<J: Send + 'static> AsyncGraphicsPool<J> {
    /// Starts the threads, which pass every job to `run` together with the flag
    /// telling that the result is not needed anymore.
    ///
    /// Returns `None` if there is no thread to do so.
    fn new(run: impl Fn(J, &AtomicBool) + Send + Sync + 'static) -> Option<Self> {
        struct RunningGuard(Arc<(Mutex<usize>, Condvar)>);
        impl Drop for RunningGuard {
            fn drop(&mut self) {
                let (running, exited) = &*self.0;
                *running.lock() -= 1;
                exited.notify_all();
            }
        }

        let cpus = std::thread::available_parallelism().map_or(4, std::num::NonZeroUsize::get);
        let (jobs, queue) = mpsc::sync_channel::<J>(ASYNC_GRAPHICS_QUEUE_CAPACITY);
        let queue = Arc::new(Mutex::new(queue));
        let run = Arc::new(run);
        let mut pool = Self {
            jobs: Some(jobs),
            cancel: Arc::new(AtomicBool::new(false)),
            running: Arc::new((Mutex::new(0), Condvar::new())),
            workers: Vec::new(),
        };
        for index in 0..(cpus / 4).clamp(1, 4) {
            let queue = Arc::clone(&queue);
            let run = Arc::clone(&run);
            let cancel = Arc::clone(&pool.cancel);
            *pool.running.0.lock() += 1;
            let running = RunningGuard(Arc::clone(&pool.running));
            let worker = std::thread::Builder::new()
                .name(format!("GPU.AsyncGraphics.{index}"))
                .stack_size(8 * 1024 * 1024)
                .spawn(move || {
                    let _running = running;
                    // Dropped before `_running`, as it may own the renderer.
                    let run = run;
                    ryujinx_common::system_interop::lower_current_thread_priority();
                    loop {
                        let job = queue.lock().recv();
                        let Ok(job) = job else {
                            break;
                        };
                        if cancel.load(Ordering::Acquire) {
                            break;
                        }
                        run(job, &cancel);
                    }
                });
            match worker {
                Ok(worker) => pool.workers.push(worker),
                Err(error) => warn!("Failed to start an async shader translation thread: {error}"),
            }
        }
        (!pool.workers.is_empty()).then_some(pool)
    }

    /// Queues `job`, or returns it if the queue is full.
    #[allow(clippy::result_large_err)]
    fn submit(&self, job: J) -> Result<(), J> {
        let Some(jobs) = &self.jobs else {
            return Err(job);
        };
        jobs.try_send(job).map_err(|error| match error {
            mpsc::TrySendError::Full(job) | mpsc::TrySendError::Disconnected(job) => job,
        })
    }
}

impl<J: Send + 'static> Drop for AsyncGraphicsPool<J> {
    /// Drops the jobs that were not started and waits for the others, which can
    /// only be canceled between translating and compiling.
    fn drop(&mut self) {
        self.cancel.store(true, Ordering::Release);
        self.jobs = None;

        let deadline = Instant::now() + ASYNC_GRAPHICS_STOP_TIMEOUT;
        let (running, exited) = &*self.running;
        let mut running = running.lock();
        while *running != 0 {
            if exited.wait_until(&mut running, deadline).timed_out() {
                break;
            }
        }
        let still_running = *running;
        drop(running);
        if still_running != 0 {
            warn!("{still_running} async shader translation threads did not stop in time.");
            return;
        }
        for worker in self.workers.drain(..) {
            let _ = worker.join();
        }
    }
}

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

/// Guest code of one graphics shader stage.
struct WatchedStage {
    /// Size of the watched code in bytes.
    size: u64,
    /// Physical memory holding the code.
    range: MultiRange,
    /// [`MemoryManager::snapshot_va_mapping_stamp`] for which `range` is valid.
    mapping_stamp: (u64, u64, u64),
    /// Write tracking of each mapped part of `range`, if the memory supports it.
    handles: Option<Vec<RegionHandle>>,
    /// Untracked write generation that `version` is valid for.
    untracked_writes: u64,
    /// CPU remap generation that `version` is valid for.
    cpu_remaps: u64,
    /// [`MemoryManager::graphics_code_generation`] that `version` is valid for, which
    /// saves checking all of the above.
    generation: u64,
    /// See [`GraphicsCodeWatch::version`].
    version: u64,
}

impl WatchedStage {
    /// Starts watching. `generation` and `version` are left to the caller.
    fn new(memory_manager: &MemoryManager, gpu_va: u64, size: u64) -> Self {
        memory_manager.watch_graphics_code_mapping(gpu_va, size);
        // Both are taken before what they guard is read.
        let cpu_remaps = memory_manager.physical().cpu_remap_generation();
        let mapping_stamp = memory_manager.snapshot_va_mapping_stamp(gpu_va, size);
        let range = memory_manager.get_physical_regions(gpu_va, size);
        let mut stage = Self {
            size,
            handles: memory_manager.track_graphics_code(&range),
            range,
            mapping_stamp,
            untracked_writes: 0,
            cpu_remaps,
            generation: 0,
            version: 0,
        };
        stage.arm(memory_manager);
        stage
    }

    /// Has writes from now on noticed.
    fn arm(&mut self, memory_manager: &MemoryManager) {
        self.untracked_writes = memory_manager.physical().untracked_write_generation();
        for handle in self.handles.iter().flatten() {
            handle.reprotect(false);
        }
    }

    /// Whether `gpu_va` still maps the watched memory, which is watched again if so.
    fn is_mapped_same(&mut self, memory_manager: &MemoryManager, gpu_va: u64) -> bool {
        memory_manager.watch_graphics_code_mapping(gpu_va, self.size);
        if self.cpu_remaps != memory_manager.physical().cpu_remap_generation() {
            return false;
        }
        if memory_manager.is_va_mapping_unchanged(gpu_va, self.size, self.mapping_stamp) {
            return true;
        }
        // Something close by was remapped, which usually is unrelated.
        let stamp = memory_manager.snapshot_va_mapping_stamp(gpu_va, self.size);
        if memory_manager.get_physical_regions(gpu_va, self.size) != self.range {
            return false;
        }
        self.mapping_stamp = stamp;
        true
    }

    /// Whether nothing was written since the last [`Self::arm`].
    fn is_unwritten(&self, memory_manager: &MemoryManager) -> bool {
        self.untracked_writes == memory_manager.physical().untracked_write_generation()
            && self
                .handles
                .as_ref()
                .is_some_and(|handles| handles.iter().all(|handle| !handle.dirty()))
    }
}

/// Notices changes of the guest code that graphics programs were compiled from.
///
/// Graphics programs are looked up by the addresses of all of their stages, and many
/// of them share some. That is why, unlike [`ShaderCodeWatch`] for compute, this tells
/// the versions of a stage apart, and leaves it to [`GraphicsVariants`] to remember
/// which programs were compiled from them.
///
/// Every stage is watched from its first use. Until the
/// [`MemoryManager::graphics_code_generation`] changes, draws can reuse the program
/// that they found last without asking again.
#[derive(Default)]
struct GraphicsCodeWatch {
    /// Address spaces that `stages` has code of.
    memory_managers: Vec<(u64, Weak<MemoryManager>)>,
    /// Stages by the address space and the GPU virtual address that they are in.
    stages: HashMap<(u64, u64), WatchedStage, BuildHasherDefault<FxHasher>>,
    /// Version that was assigned last. None is ever used twice.
    last_version: u64,
}

impl GraphicsCodeWatch {
    /// Returns a number that stays the same for as long as the `size` bytes of code at
    /// `gpu_va` definitely do.
    ///
    /// Later changes of the code are noticed even if the caller only reads it after
    /// this returns.
    fn version(&mut self, memory_manager: &Arc<MemoryManager>, gpu_va: u64, size: u64) -> u64 {
        let generation = memory_manager.graphics_code_generation();
        let key = (memory_manager.id(), gpu_va);
        let stage = match self.stages.get_mut(&key) {
            Some(stage) if stage.size >= size => {
                let is_tracked = stage.handles.is_some();
                if is_tracked && stage.generation == generation {
                    return stage.version;
                }
                if is_tracked && stage.is_mapped_same(memory_manager, gpu_va) {
                    if stage.is_unwritten(memory_manager) {
                        stage.generation = generation;
                        return stage.version;
                    }
                    stage.arm(memory_manager);
                } else {
                    *stage = WatchedStage::new(memory_manager, gpu_va, stage.size);
                }
                stage
            }
            Some(stage) => {
                *stage = WatchedStage::new(memory_manager, gpu_va, size);
                stage
            }
            None => {
                self.add_memory_manager(memory_manager);
                self.stages
                    .entry(key)
                    .or_insert_with(|| WatchedStage::new(memory_manager, gpu_va, size))
            }
        };
        if stage.handles.is_none() {
            // Writes are not going to be noticed, so nothing may rely on it.
            memory_manager.invalidate_graphics_code();
        }
        self.last_version += 1;
        stage.generation = generation;
        stage.version = self.last_version;
        stage.version
    }

    /// Makes room for the stages of an address space by dropping those of the ones that
    /// do not exist anymore.
    fn add_memory_manager(&mut self, memory_manager: &Arc<MemoryManager>) {
        let id = memory_manager.id();
        if self.memory_managers.iter().any(|&(known, _)| known == id) {
            return;
        }
        self.memory_managers
            .retain(|(_, memory_manager)| memory_manager.strong_count() != 0);
        let alive = &self.memory_managers;
        self.stages
            .retain(|(stage_id, _), _| alive.iter().any(|(id, _)| id == stage_id));
        self.memory_managers
            .push((id, Arc::downgrade(memory_manager)));
    }
}

/// Graphics shader programs that were used at the same GPU virtual addresses.
#[derive(Default)]
struct GraphicsVariants {
    /// Programs for the different code and specialization states, most recently
    /// used first.
    programs: Vec<Arc<CachedShaderProgram>>,
    /// Tells which of `programs` match the guest code without reading it.
    code: ComparedGraphicsCode,
}

/// Remembers which of the programs in [`GraphicsVariants`] match the guest code.
#[derive(Default)]
struct ComparedGraphicsCode {
    /// Size of the largest code of each stage.
    sizes: [u64; SHADER_STAGES + 1],
    /// [`GraphicsCodeWatch::version`] of each stage that `compared` is valid for.
    versions: [u64; SHADER_STAGES + 1],
    /// Programs (by address) that were compared with the current code. They are never
    /// removed from the variants, so addresses are not reused.
    compared: Vec<(usize, bool)>,
}

impl ComparedGraphicsCode {
    /// Drops all comparisons if the guest code might have changed since.
    fn refresh(
        &mut self,
        watch: &mut GraphicsCodeWatch,
        memory_manager: &Arc<MemoryManager>,
        addresses: &[u64; SHADER_STAGES + 1],
    ) {
        for (index, &address) in addresses.iter().enumerate() {
            if address == 0 || self.sizes[index] == 0 {
                continue;
            }
            let version = watch.version(memory_manager, address, self.sizes[index]);
            if self.versions[index] != version {
                self.versions[index] = version;
                self.compared.clear();
            }
        }
    }

    /// Whether `program` was compiled from the guest code as of the last
    /// [`Self::refresh`], if that is known already.
    fn known(&self, program: &Arc<CachedShaderProgram>) -> Option<bool> {
        let key = Arc::as_ptr(program) as usize;
        self.compared
            .iter()
            .find(|&&(compared, _)| compared == key)
            .map(|&(_, equal)| equal)
    }

    /// Whether `program` was compiled from the guest code, which is only read if that
    /// was not found out since the last [`Self::refresh`].
    fn is_equal(
        &mut self,
        memory_manager: &MemoryManager,
        addresses: &[u64; SHADER_STAGES + 1],
        program: &Arc<CachedShaderProgram>,
    ) -> bool {
        self.known(program).unwrap_or_else(|| {
            let equal = program
                .shaders
                .iter()
                .zip(addresses)
                .all(|(stage, &address)| {
                    is_code_equal(
                        stage,
                        &ShaderCodeAccessor::new_lazy(memory_manager, address),
                    )
                });
            self.compared.push((Arc::as_ptr(program) as usize, equal));
            equal
        })
    }
}

impl GraphicsVariants {
    /// Returns the program for the guest code at `addresses` that `is_state_equal`
    /// accepts, and makes it the most recently used one.
    fn find(
        &mut self,
        watch: &mut GraphicsCodeWatch,
        memory_manager: &Arc<MemoryManager>,
        addresses: &[u64; SHADER_STAGES + 1],
        is_state_equal: impl Fn(&CachedShaderProgram) -> bool,
    ) -> Option<Arc<CachedShaderProgram>> {
        let Self { programs, code } = self;
        code.refresh(watch, memory_manager, addresses);
        // The state is much cheaper to check than code that was not compared yet.
        let idx = programs.iter().position(|program| {
            code.known(program) != Some(false)
                && is_state_equal(program)
                && code.is_equal(memory_manager, addresses, program)
        })?;
        if idx != 0 {
            programs.swap(0, idx);
        }
        Some(Arc::clone(&programs[0]))
    }

    /// Number of programs for the guest code as of the last lookup.
    fn count_current(
        &mut self,
        memory_manager: &MemoryManager,
        addresses: &[u64; SHADER_STAGES + 1],
    ) -> usize {
        let Self { programs, code } = self;
        programs
            .iter()
            .filter(|program| code.is_equal(memory_manager, addresses, program))
            .count()
    }

    /// Adds a program, whether it matches the current guest code or not.
    fn insert(&mut self, program: &Arc<CachedShaderProgram>) {
        for (size, stage) in self.code.sizes.iter_mut().zip(&program.shaders) {
            let code = stage.as_ref().and_then(|stage| stage.code.as_ref());
            *size = code.map_or(0, |code| code.len() as u64).max(*size);
        }
        insert_unique_variant(&mut self.programs, Arc::clone(program));
    }

    /// Adds a program for the guest code at `addresses`, and returns whether that
    /// still is what it was compiled from. Later changes of the code are noticed.
    fn insert_current(
        &mut self,
        watch: &mut GraphicsCodeWatch,
        memory_manager: &Arc<MemoryManager>,
        addresses: &[u64; SHADER_STAGES + 1],
        program: &Arc<CachedShaderProgram>,
    ) -> bool {
        self.insert(program);
        self.code.refresh(watch, memory_manager, addresses);
        let is_current = self.code.is_equal(memory_manager, addresses, program);
        if !is_current {
            // The guest was faster. This draw came before that, but the next one must
            // not use the same program only because its addresses match.
            memory_manager.invalidate_graphics_code();
        }
        is_current
    }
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
fn is_code_equal(shader: &Option<CachedShaderStage>, accessor: &ShaderCodeAccessor<'_>) -> bool {
    match shader {
        None => true,
        Some(stage) => {
            if let Some(ref code) = stage.code {
                accessor.get_span(0, code.len()).as_ref() == code.as_ref()
            } else {
                true
            }
        }
    }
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
    gp_programs: HashMap<ShaderAddresses, GraphicsVariants, BuildHasherDefault<FxHasher>>,
    /// Ampere Task+Mesh shader programs keyed by stage VAs and mesh config registers.
    mesh_programs: HashMap<AmpereMeshKey, GraphicsVariants>,
    /// Watches the guest code of `gp_programs` and `mesh_programs`.
    graphics_code: GraphicsCodeWatch,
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
    /// Low-priority thread handing the pipelines left over after the
    /// synchronous startup pre-warm deadline to the backend, which compiles them
    /// in the background and makes way for `gal-render`'s own compiles. Stopped
    /// with a bounded wait on shutdown.
    bg_prewarm_cancel: Arc<AtomicBool>,
    bg_prewarm_done: Arc<(Mutex<bool>, Condvar)>,
    bg_prewarm_worker: Option<std::thread::JoinHandle<()>>,
    /// Async translation threads, started when they are needed for the first time.
    async_pool: Option<AsyncGraphicsPool<AsyncPoolJob>>,
    /// Graphics programs that `async_pool` is working on.
    async_in_flight: HashSet<AsyncGraphicsKey>,
    /// Graphics programs that `async_pool` is done with. Those without a program
    /// have to be compiled synchronously.
    async_finished: HashMap<AsyncGraphicsKey, Option<Arc<CachedShaderProgram>>>,
    /// Ampere Task + Mesh programs that `async_pool` is working on.
    async_mesh_in_flight: HashSet<AsyncMeshKey>,
    /// Ampere Task + Mesh programs that `async_pool` is done with. Those without
    /// a program have to be compiled synchronously.
    async_mesh_finished: HashMap<AsyncMeshKey, Option<Arc<CachedShaderProgram>>>,
    /// Whether `async_ready` or `async_mesh_ready` has anything in it.
    async_ready_flag: Arc<AtomicBool>,
    /// Results that were not added to the cache yet.
    async_ready: Arc<Mutex<Vec<AsyncGraphicsResult>>>,
    /// Ampere Task + Mesh results that were not added to the cache yet.
    async_mesh_ready: Arc<Mutex<Vec<AsyncMeshResult>>>,
    /// Texture pool of the program that was passed to `async_pool` last.
    async_texture_pool: Option<Arc<Vec<u8>>>,
    /// Callback fired on shader cache state changes.
    state_change_callback: Option<Arc<StateChangeCallback>>,
    /// Number of shaders that failed to load during the most recent [`Self::initialize`] pass.
    last_load_error_count: i32,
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
            gp_programs: HashMap::default(),
            mesh_programs: HashMap::new(),
            graphics_code: GraphicsCodeWatch::default(),
            programs_to_save_queue: VecDeque::new(),
            compute_shader_cache: Arc::new(Mutex::new(ComputeShaderCacheHashTable::new())),
            graphics_shader_cache: Arc::new(Mutex::new(ShaderCacheHashTable::new())),
            disk_cache_path,
            disk_cache_host_storage: host_storage,
            cache_writer,
            bg_prewarm_cancel: Arc::new(AtomicBool::new(false)),
            bg_prewarm_done: Arc::new((Mutex::new(true), Condvar::new())),
            bg_prewarm_worker: None,
            async_pool: None,
            async_in_flight: HashSet::new(),
            async_finished: HashMap::new(),
            async_mesh_in_flight: HashSet::new(),
            async_mesh_finished: HashMap::new(),
            async_ready_flag: Arc::new(AtomicBool::new(false)),
            async_ready: Arc::new(Mutex::new(Vec::new())),
            async_mesh_ready: Arc::new(Mutex::new(Vec::new())),
            async_texture_pool: None,
            state_change_callback: None,
            last_load_error_count: 0,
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
    /// Programs that were translated asynchronously are added to the cache before that.
    pub fn process_shader_cache_queue(&mut self) {
        self.absorb_async_graphics();
        self.save_compiled_programs();
    }

    /// Passes the programs at the front of the queue on to the disk cache writer,
    /// up to the first one that is still compiling.
    fn save_compiled_programs(&mut self) {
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

            let leftovers = loader.load_shaders();
            let (compute_count, graphics_count) = leftovers.remaining();

            if compute_count + graphics_count > 0 {
                self.stop_background_prewarm();
                self.bg_prewarm_cancel.store(false, Ordering::Release);
                tracing::info!(
                    "Continuing async pipeline pre-warm for {compute_count} compute and {graphics_count} graphics shaders."
                );
                let cancel = Arc::clone(&self.bg_prewarm_cancel);
                let done_signal = Arc::new((Mutex::new(false), Condvar::new()));
                let worker_done = Arc::clone(&done_signal);
                let finish_vulkan = self.context.capabilities().api == TargetApi::Vulkan;
                let finish_renderer = finish_vulkan.then(|| Arc::clone(&self.renderer));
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
                        leftovers.enqueue(&cancel);
                        if let Some(renderer) =
                            finish_renderer.filter(|_| !cancel.load(Ordering::Acquire))
                        {
                            renderer.flush_caches();
                        }
                    })
                {
                    self.bg_prewarm_done = done_signal;
                    self.bg_prewarm_worker = Some(h);
                } else if finish_vulkan {
                    self.renderer.flush_caches();
                }
            }

            let error_count = loader.error_count;
            self.last_load_error_count = error_count;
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
                    is_code_equal(&cached.shaders[0], code_accessor)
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
                insert_unique_variant(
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

        let mut shaders = vec![Some(CachedShaderStage::new_shared(
            Some(program.info),
            code,
            Some(cb1_data),
        ))];
        let to_save = self.disk_cache_host_storage.cache_enabled().then(|| {
            ProgramToSave::from_stages_taking_cb1(
                &mut shaders,
                &spec_state,
                &host_program,
                &shader_sources,
                capabilities.api,
            )
        });
        for stage in shaders.iter_mut().flatten() {
            stage.cb1_data = None;
        }

        let cp_shader = Arc::new(CachedShaderProgram::new(
            Arc::clone(&host_program),
            spec_state,
            shaders,
        ));

        {
            let mut cache = self.compute_shader_cache.lock();
            cache.add(Arc::clone(&cp_shader));
        }

        if let Some(to_save) = to_save {
            self.queue_program_to_save(to_save);
        }
        insert_unique_variant(
            &mut self.cp_programs.entry(gpu_va).or_default().programs,
            Arc::clone(&cp_shader),
        );

        cp_shader
    }

    // -----------------------------------------------------------------------
    // Graphics shader lookup
    // -----------------------------------------------------------------------

    /// Looks for a graphics program that was used at `addresses` before and
    /// matches the current guest code and state.
    ///
    /// Unlike [`Self::get_graphics_shader`], which has to be called on a miss,
    /// this does not need any of the state that only matters for compiling.
    ///
    /// The program can be used at the same addresses for as long as the
    /// [`MemoryManager::graphics_code_generation`] from before the call does not change.
    #[allow(clippy::too_many_arguments)]
    pub fn find_used_graphics_shader(
        &mut self,
        capabilities: &Capabilities,
        pool_state: &GpuChannelPoolState,
        graphics_state: &GpuChannelGraphicsState,
        addresses: &ShaderAddresses,
        transform_feedback_descriptors: Option<&[TransformFeedbackDescriptor]>,
        memory_manager: &Arc<MemoryManager>,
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
            transform_feedback_descriptors,
            memory_manager,
            cb_use_mask_provider,
        )
    }

    /// Direct multi-variant lookup (MRU-ordered).
    #[allow(clippy::too_many_arguments)]
    fn find_graphics_variant(
        &mut self,
        capabilities: &Capabilities,
        pool_state: &GpuChannelPoolState,
        graphics_state: &GpuChannelGraphicsState,
        addresses: &ShaderAddresses,
        transform_feedback_descriptors: Option<&[TransformFeedbackDescriptor]>,
        memory_manager: &Arc<MemoryManager>,
        cb_use_mask_provider: &dyn Fn(bool, usize) -> u32,
    ) -> Option<Arc<CachedShaderProgram>> {
        let may_convert = Self::may_convert_vtg_to_compute(capabilities);
        self.gp_programs.get_mut(addresses)?.find(
            &mut self.graphics_code,
            memory_manager,
            &addresses.as_array(),
            |cached| {
                Self::is_transform_feedback_equal(
                    cached
                        .specialization_state
                        .transform_feedback_descriptors
                        .as_deref(),
                    transform_feedback_descriptors,
                ) && Self::is_graphics_shader_equal(
                    capabilities,
                    pool_state,
                    graphics_state,
                    cached,
                    may_convert,
                    cb_use_mask_provider,
                )
            },
        )
    }

    /// Whether translated shaders are dumped as GLSL, which only the regular path
    /// of [`Self::get_graphics_shader`] does.
    #[must_use]
    pub fn is_dumping_glsl() -> bool {
        Self::dump_glsl_targets().is_some()
    }

    /// Hashes `value` with the fast hasher of the lookup tables.
    #[must_use]
    pub fn fast_hash(value: &impl Hash) -> u64 {
        let mut hasher = FxHasher::default();
        value.hash(&mut hasher);
        hasher.finish()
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
        ampere_root_table: Option<Arc<[u8; AMPERE_ROOT_TABLE_BYTES]>>,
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
        if let Some(program) = self.find_graphics_shader(
            capabilities,
            pool_state,
            graphics_state,
            addresses,
            transform_feedback_descriptors.as_deref(),
            memory_manager,
            cb_use_mask_provider,
        ) {
            return program;
        }

        // Not cached -- translate and compile all stages.
        let input = GraphicsTranslation {
            capabilities: capabilities.clone(),
            pool_state: *pool_state,
            graphics_state: *graphics_state,
            addresses,
            sampler_pool_maximum_id,
            pipeline,
            transform_feedback_descriptors,
            buffer_manager: Arc::new(buffer_manager.clone_uniform_binding_state()),
            is_ampere,
            ampere_root_table,
        };
        self.compile_graphics_shader(input, memory_manager)
    }

    /// Gets a graphics shader program from the cache, or returns `None` while it
    /// is being translated and compiled on another thread.
    ///
    /// `spec_hash` has to cover all of the state that programs are specialized
    /// for. Programs that cannot be compiled on another thread are compiled right
    /// away, like [`Self::get_graphics_shader`] does. Transform feedback is not
    /// supported.
    #[allow(clippy::too_many_arguments)]
    pub fn try_get_graphics_shader_async(
        &mut self,
        capabilities: &Capabilities,
        pool_state: &GpuChannelPoolState,
        graphics_state: &GpuChannelGraphicsState,
        addresses: ShaderAddresses,
        spec_hash: u64,
        sampler_pool_maximum_id: i32,
        pipeline: Option<ProgramPipelineState>,
        buffer_manager: &BufferManager,
        memory_manager: &Arc<MemoryManager>,
        cb_use_mask_provider: &dyn Fn(bool, usize) -> u32,
        is_ampere: bool,
        ampere_root_table: Option<Arc<[u8; AMPERE_ROOT_TABLE_BYTES]>>,
    ) -> Option<Arc<CachedShaderProgram>> {
        self.absorb_async_graphics();

        // Every draw comes here until the program is there. Looking it up in the
        // cache would hash the guest code each time.
        let key = AsyncGraphicsKey {
            addresses,
            spec_hash,
        };
        if self.async_in_flight.contains(&key) {
            return None;
        }

        if let Some(program) = self.find_graphics_shader(
            capabilities,
            pool_state,
            graphics_state,
            addresses,
            None,
            memory_manager,
            cb_use_mask_provider,
        ) {
            return Some(program);
        }

        let variants = self.gp_programs.entry(addresses).or_default();
        let finished = self.async_finished.get(&key);
        if let Some(Some(program)) = finished {
            // This is the program for this state even if the lookup disagrees.
            // Compiling it again would not change that, unless it was for other code.
            if variants.insert_current(
                &mut self.graphics_code,
                memory_manager,
                &addresses.as_array(),
                program,
            ) {
                return Some(Arc::clone(program));
            }
        }
        let failed = matches!(finished, Some(None));
        let variants = variants.count_current(memory_manager, &addresses.as_array());

        let input = GraphicsTranslation {
            capabilities: capabilities.clone(),
            pool_state: *pool_state,
            graphics_state: *graphics_state,
            addresses,
            sampler_pool_maximum_id,
            pipeline,
            transform_feedback_descriptors: None,
            buffer_manager: Arc::new(buffer_manager.clone_uniform_binding_state()),
            is_ampere,
            ampere_root_table,
        };
        let input = if failed || variants >= MAX_ASYNC_GRAPHICS_VARIANTS {
            input
        } else {
            match self.queue_async_graphics(key, input, memory_manager) {
                Ok(()) => return None,
                Err(input) => input,
            }
        };
        Some(self.compile_graphics_shader(input, memory_manager))
    }

    /// Passes `input` to the async translation threads, or returns it if they
    /// cannot take it.
    #[allow(clippy::result_large_err)]
    fn queue_async_graphics(
        &mut self,
        key: AsyncGraphicsKey,
        input: GraphicsTranslation,
        memory_manager: &MemoryManager,
    ) -> Result<(), GraphicsTranslation> {
        if self.async_pool.is_none() {
            self.async_pool = self.start_async_graphics_pool();
        }
        let Some(pool) = &self.async_pool else {
            return Err(input);
        };
        let Some(memory) =
            GraphicsMemorySnapshot::capture(&input, memory_manager, &mut self.async_texture_pool)
        else {
            return Err(input);
        };
        pool.submit(AsyncPoolJob::Graphics(AsyncGraphicsJob {
            key,
            input,
            memory,
        }))
        .map_err(|job| match job {
            AsyncPoolJob::Graphics(job) => job.input,
            AsyncPoolJob::AmpereMesh(_) => unreachable!("submitted Graphics job"),
        })?;
        self.async_in_flight.insert(key);
        Ok(())
    }

    /// Passes an Ampere Task + Mesh `input` to the async translation threads, or
    /// returns it if they cannot take it.
    #[allow(clippy::result_large_err)]
    fn queue_async_mesh(
        &mut self,
        key: AsyncMeshKey,
        input: AmpereMeshTranslation,
        memory_manager: &MemoryManager,
    ) -> Result<(), AmpereMeshTranslation> {
        if self.async_pool.is_none() {
            self.async_pool = self.start_async_graphics_pool();
        }
        let Some(pool) = &self.async_pool else {
            return Err(input);
        };
        let Some(memory) = GraphicsMemorySnapshot::capture_ampere_mesh(
            &input,
            memory_manager,
            &mut self.async_texture_pool,
        ) else {
            return Err(input);
        };
        pool.submit(AsyncPoolJob::AmpereMesh(AsyncMeshJob {
            key,
            input,
            memory,
        }))
        .map_err(|job| match job {
            AsyncPoolJob::AmpereMesh(job) => job.input,
            AsyncPoolJob::Graphics(_) => unreachable!("submitted AmpereMesh job"),
        })?;
        self.async_mesh_in_flight.insert(key);
        Ok(())
    }

    /// Starts the async translation threads.
    fn start_async_graphics_pool(&self) -> Option<AsyncGraphicsPool<AsyncPoolJob>> {
        let renderer = Arc::clone(&self.renderer);
        let ready = Arc::clone(&self.async_ready);
        let mesh_ready = Arc::clone(&self.async_mesh_ready);
        let ready_flag = Arc::clone(&self.async_ready_flag);
        let save = self.disk_cache_host_storage.cache_enabled();
        AsyncGraphicsPool::new(move |job, cancel| match job {
            AsyncPoolJob::Graphics(job) => {
                let key = job.key;
                // Whatever happens, the key must not stay in flight. Release builds
                // abort on panics, as they would if the GPU thread translated this.
                let program = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                    Self::run_async_graphics_job(&*renderer, job, save, cancel)
                }))
                .unwrap_or_default();
                let mut ready = ready.lock();
                ready.push(AsyncGraphicsResult { key, program });
                ready_flag.store(true, Ordering::Release);
            }
            AsyncPoolJob::AmpereMesh(job) => {
                let key = job.key;
                let program = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                    Self::run_async_ampere_mesh_job(&*renderer, job, cancel)
                }))
                .unwrap_or_default();
                let mut mesh_ready = mesh_ready.lock();
                mesh_ready.push(AsyncMeshResult { key, program });
                ready_flag.store(true, Ordering::Release);
            }
        })
    }

    /// Translates and compiles an Ampere Task + Mesh program on an async worker
    /// thread, returning `None` if it read memory outside the snapshot or was
    /// canceled.
    fn run_async_ampere_mesh_job(
        renderer: &R,
        job: AsyncMeshJob,
        cancel: &AtomicBool,
    ) -> Option<Arc<CachedShaderProgram>> {
        let AsyncMeshJob { input, memory, .. } = job;
        let (memory_manager, incomplete) = memory.into_memory_manager();
        let must_stop = || incomplete.load(Ordering::Relaxed) || cancel.load(Ordering::Acquire);

        let program =
            Self::compile_ampere_mesh_shader_inner(renderer, &input, &memory_manager, &must_stop)?;
        if must_stop() {
            return None;
        }
        if !cancel.load(Ordering::Acquire) {
            let samples = input
                .pipeline
                .map_or(1, |pipeline| pipeline.samples_count.max(1) as u32);
            program.host_program.prewarm_graphics_pipeline(samples);
        }
        Some(program)
    }

    /// Translates and compiles the program of `job`, including the parts of the
    /// host pipeline that do not depend on more state.
    ///
    /// Returns `None` if it read memory that was not copied, or if it was canceled.
    fn run_async_graphics_job(
        renderer: &R,
        job: AsyncGraphicsJob,
        save: bool,
        cancel: &AtomicBool,
    ) -> Option<AsyncGraphicsProgram> {
        let AsyncGraphicsJob { input, memory, .. } = job;
        let (memory_manager, incomplete) = memory.into_memory_manager();
        let must_stop = || incomplete.load(Ordering::Relaxed) || cancel.load(Ordering::Acquire);

        let decoded = Self::decode_graphics(&input, &memory_manager);
        // The translator panics if the code ends in the middle.
        if must_stop() {
            return None;
        }
        let translated = Self::translate_graphics(renderer, &input, &memory_manager, decoded);
        if must_stop() {
            return None;
        }

        let (program, to_save) =
            create_graphics_program(renderer, translated, save, input.capabilities.api);
        if !cancel.load(Ordering::Acquire) {
            let samples = input
                .pipeline
                .map_or(1, |pipeline| pipeline.samples_count.max(1) as u32);
            program.host_program.prewarm_graphics_pipeline(samples);
        }
        Some(AsyncGraphicsProgram { program, to_save })
    }

    /// Adds the graphics and Ampere mesh programs that were compiled on other
    /// threads since the last call to the cache.
    pub fn absorb_async_graphics(&mut self) {
        if !self.async_ready_flag.load(Ordering::Acquire) {
            return;
        }
        let (results, mesh_results) = {
            let mut ready = self.async_ready.lock();
            let mut mesh_ready = self.async_mesh_ready.lock();
            self.async_ready_flag.store(false, Ordering::Release);
            (
                std::mem::take(&mut *ready),
                std::mem::take(&mut *mesh_ready),
            )
        };
        for AsyncGraphicsResult { key, program } in results {
            self.async_in_flight.remove(&key);
            let program = program.map(|compiled| self.add_async_graphics(key.addresses, compiled));
            self.async_finished.insert(key, program);
        }
        for AsyncMeshResult { key, program } in mesh_results {
            self.async_mesh_in_flight.remove(&key);
            if let Some(program) = &program {
                self.mesh_programs
                    .entry(key.key)
                    .or_default()
                    .insert(program);
            }
            self.async_mesh_finished.insert(key, program);
        }
    }

    /// Adds a program that was compiled on another thread to the cache, unless
    /// there is an equal one by now. Returns the one to use.
    ///
    /// State that turns out not to matter for a program can have it compiled more
    /// than once, and so can small draws, which do not wait for it.
    fn add_async_graphics(
        &mut self,
        addresses: ShaderAddresses,
        compiled: AsyncGraphicsProgram,
    ) -> Arc<CachedShaderProgram> {
        let AsyncGraphicsProgram { program, to_save } = compiled;
        let accessors: [Option<ShaderCodeAccessor<'_>>; 6] = std::array::from_fn(|index| {
            let stage = program.shaders.get(index)?.as_ref()?;
            Some(ShaderCodeAccessor::from_bytes(
                stage.code.as_deref()?.to_vec(),
            ))
        });
        let spec = &program.specialization_state;
        let capabilities = self.context.capabilities();
        let existing = {
            let mut cache = self.graphics_shader_cache.lock();
            let existing = Self::find_graphics_shader_by_code(
                &cache,
                capabilities,
                // Programs do not depend on it.
                &GpuChannelPoolState::new(0, 0, 0),
                &spec.graphics_state,
                spec.transform_feedback_descriptors.as_deref(),
                &std::array::from_fn(|index| accessors[index].as_ref()),
                &|_, stage| spec.constant_buffer_use[stage],
            );
            if existing.is_none() {
                cache.add(Arc::clone(&program));
            }
            existing
        };

        let program = if let Some(existing) = existing {
            existing
        } else {
            if let Some(to_save) = to_save {
                self.queue_program_to_save(to_save);
            }
            program
        };
        // The guest may have replaced the code by now, which the next lookup finds out.
        self.gp_programs
            .entry(addresses)
            .or_default()
            .insert(&program);
        program
    }

    /// Looks for a graphics program that matches the guest code at `addresses`
    /// and the current state.
    #[allow(clippy::too_many_arguments)]
    fn find_graphics_shader(
        &mut self,
        capabilities: &Capabilities,
        pool_state: &GpuChannelPoolState,
        graphics_state: &GpuChannelGraphicsState,
        addresses: ShaderAddresses,
        transform_feedback_descriptors: Option<&[TransformFeedbackDescriptor]>,
        memory_manager: &Arc<MemoryManager>,
        cb_use_mask_provider: &dyn Fn(bool, usize) -> u32,
    ) -> Option<Arc<CachedShaderProgram>> {
        // Fast path: programs already used at these addresses.
        if let Some(program) = self.find_graphics_variant(
            capabilities,
            pool_state,
            graphics_state,
            &addresses,
            transform_feedback_descriptors,
            memory_manager,
            cb_use_mask_provider,
        ) {
            return Some(program);
        }

        let owned_accessors = Self::graphics_code_accessors(&addresses, memory_manager);
        let code_accessors: [Option<&ShaderCodeAccessor<'_>>; 6] =
            std::array::from_fn(|index| owned_accessors[index].as_ref());

        // Check hash table cache.
        let program = Self::find_graphics_shader_by_code(
            &self.graphics_shader_cache.lock(),
            capabilities,
            pool_state,
            graphics_state,
            transform_feedback_descriptors,
            &code_accessors,
            cb_use_mask_provider,
        )?;
        self.insert_current_graphics_shader(addresses, &program, memory_manager);
        Some(program)
    }

    /// Looks for a graphics program for the guest code behind `code_accessors` and the
    /// passed state, whatever address it was used at.
    fn find_graphics_shader_by_code(
        cache: &ShaderCacheHashTable,
        capabilities: &Capabilities,
        pool_state: &GpuChannelPoolState,
        graphics_state: &GpuChannelGraphicsState,
        transform_feedback_descriptors: Option<&[TransformFeedbackDescriptor]>,
        code_accessors: &[Option<&ShaderCodeAccessor<'_>>; 6],
        cb_use_mask_provider: &dyn Fn(bool, usize) -> u32,
    ) -> Option<Arc<CachedShaderProgram>> {
        let may_convert = Self::may_convert_vtg_to_compute(capabilities);
        let (found, _cached_guest_code) = cache.try_find(
            capabilities,
            pool_state,
            graphics_state,
            code_accessors,
            may_convert,
            cb_use_mask_provider,
        );
        let has_same_transform_feedback = |program: &CachedShaderProgram| {
            Self::is_transform_feedback_equal(
                program
                    .specialization_state
                    .transform_feedback_descriptors
                    .as_deref(),
                transform_feedback_descriptors,
            )
        };
        let found = found?;
        if has_same_transform_feedback(&found) {
            return Some(found);
        }

        // The table does not tell programs that only differ in transform feedback apart.
        // There usually is at most one of them for the same code, and it only is looked
        // for until it was used at these addresses.
        cache
            .get_programs()
            .find(|program| {
                has_same_transform_feedback(program)
                    && Self::is_graphics_shader_equal(
                        capabilities,
                        pool_state,
                        graphics_state,
                        program,
                        may_convert,
                        cb_use_mask_provider,
                    )
                    && program
                        .shaders
                        .iter()
                        .zip(code_accessors)
                        .all(|(stage, accessor)| match accessor {
                            Some(accessor) => stage.is_some() && is_code_equal(stage, accessor),
                            None => stage.is_none(),
                        })
            })
            .cloned()
    }

    /// Adds a program for the guest code at `addresses` to those that are found there
    /// without hashing the code.
    fn insert_current_graphics_shader(
        &mut self,
        addresses: ShaderAddresses,
        program: &Arc<CachedShaderProgram>,
        memory_manager: &Arc<MemoryManager>,
    ) {
        self.gp_programs
            .entry(addresses)
            .or_default()
            .insert_current(
                &mut self.graphics_code,
                memory_manager,
                &addresses.as_array(),
                program,
            );
    }

    /// Lazy guest code accessors, one per non-zero stage address: only the
    /// exact byte prefixes queried by the partitioned hash table are read
    /// from guest memory (mirrors C# `ShaderCodeAccessor`).
    fn graphics_code_accessors<'a>(
        addresses: &ShaderAddresses,
        memory_manager: &'a MemoryManager,
    ) -> [Option<ShaderCodeAccessor<'a>>; 6] {
        addresses.as_array().map(|address| {
            (address != 0).then(|| ShaderCodeAccessor::new_lazy(memory_manager, address))
        })
    }

    /// Translates, compiles and adds a graphics program that is not cached.
    fn compile_graphics_shader(
        &mut self,
        input: GraphicsTranslation,
        memory_manager: &Arc<MemoryManager>,
    ) -> Arc<CachedShaderProgram> {
        let prof = ryujinx_common::performance_counter::perf_prof::enabled();
        let addresses = input.addresses;

        let t_trans = prof.then(Instant::now);
        let decoded = Self::decode_graphics(&input, memory_manager);
        let translated =
            Self::translate_graphics(self.context.renderer(), &input, memory_manager, decoded);
        if let Some(t0) = t_trans {
            ryujinx_common::performance_counter::perf_prof::record_shader_translate(
                u64::try_from(t0.elapsed().as_nanos()).unwrap_or(u64::MAX),
            );
        }

        let t_prog = prof.then(Instant::now);
        let save = self.disk_cache_host_storage.cache_enabled();
        let api = self.context.capabilities().api;
        let (gp_shader, to_save) =
            create_graphics_program(self.context.renderer(), translated, save, api);
        if let Some(t0) = t_prog {
            ryujinx_common::performance_counter::perf_prof::record_shader_create_prog(
                u64::try_from(t0.elapsed().as_nanos()).unwrap_or(u64::MAX),
            );
        }

        {
            let mut cache = self.graphics_shader_cache.lock();
            cache.add(Arc::clone(&gp_shader));
        }

        if let Some(to_save) = to_save {
            self.queue_program_to_save(to_save);
        }

        self.insert_current_graphics_shader(addresses, &gp_shader, memory_manager);

        gp_shader
    }

    /// Decodes all stages of a graphics program.
    ///
    /// Besides `input`, this only depends on the memory behind `memory_manager`,
    /// so it can run on any thread.
    fn decode_graphics(
        input: &GraphicsTranslation,
        memory_manager: &Arc<MemoryManager>,
    ) -> DecodedGraphics {
        let GraphicsTranslation {
            ref capabilities,
            ref pool_state,
            ref graphics_state,
            addresses,
            sampler_pool_maximum_id,
            pipeline,
            ref transform_feedback_descriptors,
            ref buffer_manager,
            is_ampere,
            ref ampere_root_table,
        } = *input;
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
            transform_feedback_descriptors.clone(),
        );
        shared_accessor_state
            .ampere_root_table
            .clone_from(ampere_root_table);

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
                    Arc::clone(buffer_manager),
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
                        Arc::clone(buffer_manager),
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

        DecodedGraphics {
            translator_contexts,
            accessor_state: shared_accessor_state,
            specialization_state: spec_state_arc,
        }
    }

    /// Translates a graphics program that was decoded with the same `input` and
    /// `memory_manager`.
    ///
    /// Like decoding, this can run on any thread. `renderer` is needed to compile
    /// stages that were converted to compute.
    fn translate_graphics(
        renderer: &R,
        input: &GraphicsTranslation,
        memory_manager: &MemoryManager,
        decoded: DecodedGraphics,
    ) -> TranslatedGraphics {
        let GraphicsTranslation {
            ref capabilities,
            ref graphics_state,
            addresses,
            pipeline,
            ref transform_feedback_descriptors,
            ref buffer_manager,
            ..
        } = *input;
        let DecodedGraphics {
            mut translator_contexts,
            accessor_state: shared_accessor_state,
            specialization_state: spec_state_arc,
        } = decoded;
        let owned_accessors = Self::graphics_code_accessors(&addresses, memory_manager);
        let code_accessors: [Option<&ShaderCodeAccessor<'_>>; 6] =
            std::array::from_fn(|index| owned_accessors[index].as_ref());
        let tf_enabled = transform_feedback_descriptors.is_some();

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

        if translator_contexts[3].is_some() {
            spec_state_arc.lock().record_tessellation_mode();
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

                    let used_attrs = if vertex_a.definitions().ia_indexing
                        || current.definitions().ia_indexing
                    {
                        u32::MAX
                    } else {
                        vertex_a.attribute_usage().used_input_attributes
                            | current.attribute_usage().used_input_attributes
                    };
                    spec_state_arc
                        .lock()
                        .record_used_vertex_attributes(used_attrs);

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

                    shaders[0] = Some(CachedShaderStage::new_shared(None, code_a, Some(cb1_a)));
                    shaders[1] = Some(CachedShaderStage::new_shared(
                        Some(translated.info.clone()),
                        code_b,
                        Some(cb1_b),
                    ));
                    program = translated;
                } else {
                    let current = translator_contexts[stage_index + 1].as_mut().unwrap();
                    if stage_index == 0 {
                        let used_attrs = if current.definitions().ia_indexing {
                            u32::MAX
                        } else {
                            current.attribute_usage().used_input_attributes
                        };
                        spec_state_arc
                            .lock()
                            .record_used_vertex_attributes(used_attrs);
                    }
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

                    shaders[stage_index + 1] = Some(CachedShaderStage::new_shared(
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
                    let as_compute_host =
                        Arc::new(renderer.create_program(&[source], as_compute_info))
                            as Arc<dyn Program>;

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
            } else if stage_index == 1 && translator_contexts[3].is_some() {
                // TES without TCS: synthesize a passthrough TCS that forwards
                // VS outputs to TES and writes tessellation levels from
                // SupportBuffer.
                if let (Some(vs_ctx), Some(tes_ctx)) = (
                    translator_contexts[1].as_ref(),
                    translator_contexts[3].as_ref(),
                ) {
                    let patch_vertices = graphics_state.patch_control_points.clamp(1, 32) as i32;
                    let tes_used_inputs = if tes_ctx.definitions().ia_indexing {
                        u32::MAX
                    } else {
                        tes_ctx.attribute_usage().used_input_attributes
                    };
                    spec_state_arc.lock().record_patch_control_points();
                    let tcs_passthrough = vs_ctx
                        .generate_tessellation_control_passthrough(patch_vertices, tes_used_inputs);
                    shader_sources.push(Self::create_shader_source(&tcs_passthrough));
                }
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

        TranslatedGraphics {
            sources: shader_sources,
            info: info_builder.build(pipeline, false),
            vertex_as_compute,
            geometry_as_compute,
            specialization_state: spec_state,
            shaders,
        }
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

    /// Addresses of the guest code that each of the stages of an Ampere Task + Mesh
    /// program is compared with.
    const fn mesh_code_addresses(key: &AmpereMeshKey) -> [u64; SHADER_STAGES + 1] {
        // See `compile_ampere_mesh_shader_inner` for where the stages go.
        if key.task_va != 0 {
            [0, key.task_va, 0, key.mesh_va, key.gs_sph_va, key.frag_va]
        } else {
            [0, key.mesh_va, 0, 0, key.gs_sph_va, key.frag_va]
        }
    }

    /// Looks for an Ampere Task + Mesh program that was used with `key` before
    /// and matches the current guest code and state.
    ///
    /// Unlike [`Self::get_ampere_mesh_shader`], which has to be called on a miss,
    /// this does not need any of the state that only matters for compiling.
    pub fn find_used_ampere_mesh_shader(
        &mut self,
        capabilities: &Capabilities,
        pool_state: &GpuChannelPoolState,
        graphics_state: &GpuChannelGraphicsState,
        key: &AmpereMeshKey,
        memory_manager: &Arc<MemoryManager>,
        cb_use_mask_provider: &dyn Fn(bool, usize) -> u32,
    ) -> Option<Arc<CachedShaderProgram>> {
        let mesh_graphics_state = Self::mesh_graphics_state(graphics_state);
        self.mesh_programs.get_mut(key)?.find(
            &mut self.graphics_code,
            memory_manager,
            &Self::mesh_code_addresses(key),
            |existing| {
                Self::is_graphics_shader_equal(
                    capabilities,
                    pool_state,
                    &mesh_graphics_state,
                    existing,
                    false,
                    cb_use_mask_provider,
                )
            },
        )
    }

    /// Adds a program for the guest code that `key` refers to.
    fn insert_current_mesh_shader(
        &mut self,
        key: AmpereMeshKey,
        program: &Arc<CachedShaderProgram>,
        memory_manager: &Arc<MemoryManager>,
    ) {
        self.mesh_programs.entry(key).or_default().insert_current(
            &mut self.graphics_code,
            memory_manager,
            &Self::mesh_code_addresses(&key),
            program,
        );
    }

    /// Gets an Ampere (`NVC797`) Task + Mesh shader program from the cache, or
    /// returns `None` while it is being translated and compiled on another thread.
    ///
    /// Mirrors [`Self::try_get_graphics_shader_async`]: `spec_hash` covers all
    /// specialization state; programs that cannot be compiled asynchronously or
    /// exceed `MAX_ASYNC_GRAPHICS_VARIANTS` fall back to synchronous compilation.
    #[allow(clippy::too_many_arguments)]
    pub fn try_get_ampere_mesh_shader_async(
        &mut self,
        capabilities: &Capabilities,
        pool_state: &GpuChannelPoolState,
        graphics_state: &GpuChannelGraphicsState,
        key: AmpereMeshKey,
        spec_hash: u64,
        sampler_pool_maximum_id: i32,
        pipeline: Option<ProgramPipelineState>,
        buffer_manager: &BufferManager,
        memory_manager: &Arc<MemoryManager>,
        cb_use_mask_provider: &dyn Fn(bool, usize) -> u32,
        ampere_root_table: Option<Arc<[u8; crate::constants::AMPERE_ROOT_TABLE_BYTES]>>,
    ) -> Option<Arc<CachedShaderProgram>> {
        self.absorb_async_graphics();

        let async_key = AsyncMeshKey { key, spec_hash };
        if self.async_mesh_in_flight.contains(&async_key) {
            return None;
        }

        if let Some(program) = self.find_used_ampere_mesh_shader(
            capabilities,
            pool_state,
            graphics_state,
            &key,
            memory_manager,
            cb_use_mask_provider,
        ) {
            return Some(program);
        }

        let code_addresses = Self::mesh_code_addresses(&key);
        let variants = self.mesh_programs.entry(key).or_default();
        let finished = self.async_mesh_finished.get(&async_key);
        if let Some(Some(program)) = finished {
            if variants.insert_current(
                &mut self.graphics_code,
                memory_manager,
                &code_addresses,
                program,
            ) {
                return Some(Arc::clone(program));
            }
        }
        let failed = matches!(finished, Some(None));
        let variants = variants.count_current(memory_manager, &code_addresses);

        let input = AmpereMeshTranslation {
            capabilities: capabilities.clone(),
            pool_state: *pool_state,
            graphics_state: *graphics_state,
            key,
            sampler_pool_maximum_id,
            pipeline,
            buffer_manager: Arc::new(buffer_manager.clone_uniform_binding_state()),
            ampere_root_table,
        };
        let input = if failed || variants >= MAX_ASYNC_GRAPHICS_VARIANTS {
            input
        } else {
            match self.queue_async_mesh(async_key, input, memory_manager) {
                Ok(()) => return None,
                Err(input) => input,
            }
        };
        let cached = Self::compile_ampere_mesh_shader_inner(
            self.context.renderer(),
            &input,
            memory_manager,
            &|| false,
        )
        .expect("synchronous Ampere mesh compilation cannot cancel");
        self.insert_current_mesh_shader(key, &cached, memory_manager);
        Some(cached)
    }

    /// Gets (or compiles) a compute-emulated Ampere (`NVC797`) Task + Mesh
    /// shader pipeline paired with its passthrough VS + Fragment graphics program.
    #[allow(clippy::too_many_arguments)]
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
        self.absorb_async_graphics();
        if let Some(program) = self.find_used_ampere_mesh_shader(
            capabilities,
            pool_state,
            graphics_state,
            &key,
            memory_manager,
            cb_use_mask_provider,
        ) {
            return program;
        }
        let input = AmpereMeshTranslation {
            capabilities: capabilities.clone(),
            pool_state: *pool_state,
            graphics_state: *graphics_state,
            key,
            sampler_pool_maximum_id,
            pipeline,
            buffer_manager: Arc::new(buffer_manager.clone_uniform_binding_state()),
            ampere_root_table,
        };
        let cached = Self::compile_ampere_mesh_shader_inner(
            self.context.renderer(),
            &input,
            memory_manager,
            &|| false,
        )
        .expect("synchronous Ampere mesh compilation cannot cancel");
        self.insert_current_mesh_shader(key, &cached, memory_manager);
        cached
    }

    /// Translates and compiles a compute-emulated Ampere (`NVC797`) Task + Mesh
    /// shader pipeline, returning `None` if `must_stop()` becomes `true`.
    #[allow(clippy::too_many_lines)]
    fn compile_ampere_mesh_shader_inner(
        renderer: &R,
        input: &AmpereMeshTranslation,
        memory_manager: &Arc<MemoryManager>,
        must_stop: &dyn Fn() -> bool,
    ) -> Option<Arc<CachedShaderProgram>> {
        use ryujinx_graphics_gal::PrimitiveTopology;
        use ryujinx_graphics_shader::translation::mesh_emulation::{
            AmpereMeshStageKind, MeshRecordLayout, compute_stage_memory_layout,
        };
        use ryujinx_graphics_shader::translation::resource_reservations::ResourceReservations;
        use ryujinx_graphics_shader::translation::shader_header::ShaderHeader;

        let capabilities = &input.capabilities;
        let key = input.key;
        let mesh_graphics_state = Self::mesh_graphics_state(&input.graphics_state);
        let buffer_manager = Arc::clone(&input.buffer_manager);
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
            input.pipeline,
            None,
        )));
        let mut shared_accessor_state = GpuAccessorState::new(
            input.sampler_pool_maximum_id,
            input.pool_state,
            GpuChannelComputeState::default(),
            mesh_graphics_state,
            Some(Arc::clone(&spec_state_arc)),
            None,
        );
        shared_accessor_state.ampere_root_table = input.ampere_root_table.clone();
        // Reserve CB 1 + SB 0/1/2 + BufferTextures matching VtgAsCompute layout.
        shared_accessor_state
            .resource_counts
            .initialize_reserved_counts(capabilities.supports_transform_feedback, false, true);

        let mut shaders: Vec<Option<CachedShaderStage>> =
            (0..=SHADER_STAGES).map(|_| None).collect();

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
            // Only kept to notice when the guest replaces it.
            let header =
                Self::read_shader_code(memory_manager, None, key.gs_sph_va, SHADER_HEADER_SIZE);
            shaders[4] = Some(CachedShaderStage::new_shared(None, header, None));
            ShaderHeader::new(&probe_acc, key.gs_sph_va).collect_vtg_output_components()
        } else {
            Vec::new()
        };
        drop(probe_acc);
        if must_stop() {
            return None;
        }

        let record = MeshRecordLayout::build(
            &vertex_comps,
            &prim_comps,
            capabilities.supports_layer_vertex_tessellation,
            capabilities.supports_viewport_index_vertex_tessellation,
        );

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
            if must_stop() {
                return None;
            }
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
                if must_stop() {
                    return None;
                }
            }
            task_ctx.definitions_mut().stage = ShaderStage::Vertex;
            let task_prog = task_ctx.translate_ampere_mesh(&task_cfg, &task_layout, None);
            if must_stop() {
                return None;
            }
            task_smem_total = task_layout.total_smem_bytes;
            payload_stride_words = task_layout.payload_words.max(32);

            let code =
                Self::read_shader_code(memory_manager, None, task_ctx.address(), task_ctx.size());
            shaders[1] = Some(CachedShaderStage::new_shared(
                Some(task_prog.info.clone()),
                code,
                None,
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
            let task_host =
                Arc::new(renderer.create_program(&[task_src], task_info)) as Arc<dyn Program>;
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
        if must_stop() {
            return None;
        }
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
            if must_stop() {
                return None;
            }
        }
        mesh_ctx.definitions_mut().stage = mesh_stage_enum;
        let mesh_prog = mesh_ctx.translate_ampere_mesh(&mesh_cfg, &mesh_layout, Some(&record));
        if must_stop() {
            return None;
        }

        let code =
            Self::read_shader_code(memory_manager, None, mesh_ctx.address(), mesh_ctx.size());
        shaders[mesh_stage_idx + 1] = Some(CachedShaderStage::new_shared(
            Some(mesh_prog.info.clone()),
            code,
            None,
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
        let mesh_host =
            Arc::new(renderer.create_program(&[mesh_src], mesh_info)) as Arc<dyn Program>;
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
            if must_stop() {
                return None;
            }
            let fs_prog = fs_ctx.translate(false);
            if must_stop() {
                return None;
            }
            let code =
                Self::read_shader_code(memory_manager, None, fs_ctx.address(), fs_ctx.size());
            shaders[5] = Some(CachedShaderStage::new_shared(
                Some(fs_prog.info.clone()),
                code,
                None,
            ));
            shader_sources.push(Self::create_shader_source(&fs_prog));
            info_builder.add_stage_info(&fs_prog.info, false);
        }

        drop(shared_accessor_state);
        if must_stop() {
            return None;
        }
        let spec_state = Arc::try_unwrap(spec_state_arc)
            .expect("mesh spec state still shared")
            .into_inner();

        let host_program = Arc::new(
            renderer.create_program(&shader_sources, info_builder.build(input.pipeline, false)),
        ) as Arc<dyn Program>;

        if std::env::var_os("RYUJINX_GTS_TRACE").is_some() {
            let cbm = [
                buffer_manager.get_graphics_uniform_buffer_use_mask(0),
                buffer_manager.get_graphics_uniform_buffer_use_mask(1),
                buffer_manager.get_graphics_uniform_buffer_use_mask(2),
                buffer_manager.get_graphics_uniform_buffer_use_mask(3),
                buffer_manager.get_graphics_uniform_buffer_use_mask(4),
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

        Some(Arc::new(CachedShaderProgram::with_ampere_mesh(
            host_program,
            ampere_mesh,
            spec_state,
            shaders,
        )))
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
    ) -> Option<Arc<[u8]>> {
        if size > 0 {
            let len = size as usize;
            if let Some(acc) = code_accessor {
                let span = acc.get_span(0, len);
                if span.len() >= len {
                    return Some(Arc::from(span.into_owned()));
                }
            }
            return Some(Arc::from(
                memory_manager.get_span_mapped(address, len, false),
            ));
        }
        code_accessor.map(|a| Arc::from(a.data().to_vec()))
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
    #[cfg(test)]
    fn enqueue_program_to_save(&mut self, program: &CachedShaderProgram, sources: &[ShaderSource]) {
        if self.disk_cache_host_storage.cache_enabled() {
            let api = self.context.capabilities().api;
            self.queue_program_to_save(ProgramToSave::new(program, sources, api));
        }
    }

    fn queue_program_to_save(&mut self, program: ProgramToSave) {
        self.programs_to_save_queue.push_back(program);
        // Normally left to present(), which does not hold up any draws. Long
        // pre-Frame-1 shader warmups (e.g. Unity titles) still have to stream
        // to disk before that.
        if self.programs_to_save_queue.len() >= MAX_PROGRAMS_TO_SAVE {
            self.save_compiled_programs();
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
    /// Whether programs that were translated for `cached` transform feedback also work for
    /// `current`.
    pub(crate) fn is_transform_feedback_equal(
        cached: Option<&[TransformFeedbackDescriptor]>,
        current: Option<&[TransformFeedbackDescriptor]>,
    ) -> bool {
        match (cached, current) {
            (None, None) => true,
            (Some(cached), Some(current)) => {
                cached.len() == current.len()
                    && cached.iter().zip(current).all(|(cached, current)| {
                        // The rest does not matter for buffers that nothing is written to.
                        cached.varying_count == current.varying_count
                            && (cached.varying_count == 0
                                || (cached.buffer_index == current.buffer_index
                                    && cached.stride == current.stride
                                    && cached.as_bytes() == current.as_bytes()))
                    })
            }
            _ => false,
        }
    }

    /// Returns the number of shaders that failed to load during the most recent
    /// [`Self::initialize`] pass.
    #[must_use]
    pub const fn last_load_error_count(&self) -> i32 {
        self.last_load_error_count
    }

    /// Waits until the background leftover-enqueue thread spawned by
    /// [`Self::initialize`] finishes handing all shaders to the backend and
    /// calling `flush_caches()`, forwarding `cancel` if triggered.
    pub fn wait_background_prewarm_enqueue(&mut self, cancel: &AtomicBool) {
        const POLL_INTERVAL: Duration = Duration::from_millis(50);
        const CANCEL_STOP_TIMEOUT: Duration = Duration::from_millis(250);
        let Some(handle) = self.bg_prewarm_worker.take() else {
            return;
        };
        let (lock, cvar) = &*self.bg_prewarm_done;
        let mut done = lock.lock();
        while !*done {
            if cancel.load(Ordering::Acquire) {
                self.bg_prewarm_cancel.store(true, Ordering::Release);
                let _ = cvar.wait_for(&mut done, CANCEL_STOP_TIMEOUT);
                break;
            }
            let _ = cvar.wait_for(&mut done, POLL_INTERVAL);
        }
        let finished = *done;
        drop(done);
        if finished {
            let _ = handle.join();
        }
    }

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
        self.async_pool = None;
        let compiled = std::mem::take(&mut *self.async_ready.lock());
        self.programs_to_save_queue.extend(
            compiled
                .into_iter()
                .filter_map(|result| result.program?.to_save),
        );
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

    thread_local! {
        /// Sample counts that programs were prewarmed for on this thread.
        static PREWARMED: std::cell::RefCell<Vec<u32>> =
            const { std::cell::RefCell::new(Vec::new()) };
    }

    impl ryujinx_graphics_gal::Program for MockProgram {
        fn check_program_link(&self, _blocking: bool) -> ProgramLinkStatus {
            ProgramLinkStatus::Success
        }
        fn prewarm_graphics_pipeline(&self, samples: u32) {
            PREWARMED.with_borrow_mut(|prewarmed| prewarmed.push(samples));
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

    #[test]
    fn default_flags_keep_loads_before_later_stores() {
        use ryujinx_graphics_shader::descriptors::SetBindingPair;

        struct CodeAccessor(Vec<u64>);

        impl GpuAccessorTrait for CodeAccessor {
            fn get_code(&self, address: u64, _minimum_size: i32) -> &[u64] {
                &self.0[address as usize / 8..]
            }
            fn create_constant_buffer_binding(&self, index: i32) -> SetBindingPair {
                SetBindingPair::new(0, index + 1)
            }
            fn create_image_binding(&self, _count: i32, _is_buffer: bool) -> SetBindingPair {
                SetBindingPair::new(3, 0)
            }
            fn create_storage_buffer_binding(&self, index: i32) -> SetBindingPair {
                SetBindingPair::new(1, index)
            }
            fn create_texture_binding(&self, _count: i32, _is_buffer: bool) -> SetBindingPair {
                SetBindingPair::new(2, 0)
            }
            fn query_sampler_array_length_from_pool(&self) -> i32 {
                1
            }
            fn query_texture_array_length_from_buffer(&self, _slot: i32) -> i32 {
                1
            }
            fn query_texture_array_length_from_pool(&self) -> i32 {
                1
            }
        }

        // Swaps two words of shared memory.
        const SCHEDULING: u64 = 0x001f_c400_fe20_07f6;
        const EXIT: u64 = 0xe300_0000_0007_000f;
        let load = |register: u64, offset: u64| 0xef4c_0000_0007_ff00 | (offset << 20) | register;
        let store = |register: u64, offset: u64| 0xef5c_0000_0007_ff00 | (offset << 20) | register;
        let code = vec![
            SCHEDULING,
            load(0, 0),
            load(1, 4),
            store(1, 0),
            SCHEDULING,
            store(0, 4),
            EXIT,
            EXIT,
        ];

        let options = ShaderCache::<MockRenderer>::create_translation_options(
            TargetApi::OpenGl,
            DEFAULT_FLAGS | TranslationFlags::COMPUTE,
        );
        let mut context = translator::create_context(0, Box::new(CodeAccessor(code)), options);
        let glsl = context.translate(false).code.unwrap();

        let position = |pattern: &str| {
            glsl.find(pattern)
                .unwrap_or_else(|| panic!("no `{pattern}` in:\n{glsl}"))
        };
        let first_store = position("shared_memory[0] =");
        assert!(position("(shared_memory[0])") < first_store, "{glsl}");
        assert!(position("(shared_memory[1])") < first_store, "{glsl}");
    }

    // -----------------------------------------------------------------------
    // Saving
    // -----------------------------------------------------------------------

    #[test]
    fn programs_are_saved_at_the_end_of_the_frame() {
        let dir = tempfile::tempdir().unwrap();
        let config = crate::graphics_config::GraphicsConfig {
            enable_shader_cache: true,
            title_id: Some("0100000000000000".to_string()),
            cache_dir: Some(dir.path().to_path_buf()),
            ..Default::default()
        };
        let ctx = Arc::new(GpuContext::new(
            MockRenderer,
            config,
            ryujinx_common::configuration::DirtyHacks::default(),
        ));
        ctx.set_gpu_thread();
        let renderer = ctx.renderer_arc();
        let mut cache = ShaderCache::new(ctx, renderer);

        let program = CachedShaderProgram::new(
            Arc::new(MockProgram),
            ShaderSpecializationState::new_compute(&GpuChannelComputeState::default()),
            vec![Some(CachedShaderStage::new(None, None, None))],
        );

        // These finished compiling, but only the frame end looks at that.
        for queued in 1..MAX_PROGRAMS_TO_SAVE {
            cache.enqueue_program_to_save(&program, &[]);
            assert_eq!(cache.programs_to_save_queue.len(), queued);
        }
        cache.process_shader_cache_queue();
        assert!(cache.programs_to_save_queue.is_empty());

        // Without frames, they are not held back forever.
        for _ in 0..MAX_PROGRAMS_TO_SAVE {
            cache.enqueue_program_to_save(&program, &[]);
        }
        assert!(cache.programs_to_save_queue.is_empty());
    }

    // -----------------------------------------------------------------------
    // Lookup hash
    // -----------------------------------------------------------------------

    #[test]
    fn fast_hash_spreads_nearby_addresses() {
        let hash = |vertex_b, fragment| {
            ShaderCache::<MockRenderer>::fast_hash(&ShaderAddresses {
                vertex_b,
                fragment,
                ..ShaderAddresses::default()
            })
        };
        assert_eq!(hash(0x1000, 0x2000), hash(0x1000, 0x2000));
        assert_ne!(hash(0x1000, 0x2000), hash(0x2000, 0x1000));

        // Shaders are aligned, so the low bits of all addresses are the same. The
        // hash map picks the bucket with those of the hash.
        let buckets: HashSet<u64> = (0..256)
            .map(|index| hash(0x5_0000_0000 + index * 0x100, 0x5_0100_0000) & 0xFF)
            .collect();
        assert!(buckets.len() > 128, "only {} buckets", buckets.len());
    }

    // -----------------------------------------------------------------------
    // Async graphics translation
    // -----------------------------------------------------------------------

    const CODE_PA: u64 = 0x1_0000;
    const CODE_VA: u64 = 0x100_0000;
    const POOL_PA: u64 = 0x2_0000;
    const POOL_VA: u64 = 0x200_0000;
    const UNIFORM_PA: u64 = 0x3_0000;
    const UNIFORM_VA: u64 = 0x300_0000;

    /// A shader cache together with guest memory that has a vertex shader, a
    /// texture pool, and a constant buffer.
    struct AsyncFixture {
        cache: ShaderCache<MockRenderer>,
        physical: Arc<crate::memory::PhysicalMemory>,
        memory_manager: Arc<MemoryManager>,
        buffer_manager: BufferManager,
        _cache_dir: tempfile::TempDir,
    }

    impl AsyncFixture {
        const ADDRESSES: ShaderAddresses = ShaderAddresses {
            vertex_a: 0,
            vertex_b: CODE_VA,
            tess_control: 0,
            tess_evaluation: 0,
            geometry: 0,
            fragment: 0,
        };

        fn new() -> Self {
            let cache_dir = tempfile::tempdir().unwrap();
            let config = crate::graphics_config::GraphicsConfig {
                enable_shader_cache: true,
                title_id: Some("0100000000000000".to_string()),
                cache_dir: Some(cache_dir.path().to_path_buf()),
                ..Default::default()
            };
            let ctx = Arc::new(GpuContext::new(
                MockRenderer,
                config,
                ryujinx_common::configuration::DirtyHacks::default(),
            ));
            ctx.set_gpu_thread();
            let renderer = ctx.renderer_arc();

            let (buffer_renderer, physical, buffer_ctx) =
                crate::memory::buffer::tests_support::make_test_deps(0x10_0000);
            let memory_manager = Arc::new(MemoryManager::new(Box::new(Arc::clone(&physical))));
            memory_manager.map(CODE_PA, CODE_VA, PAGE_SIZE, PteKind::Pitch);
            memory_manager.map(POOL_PA, POOL_VA, PAGE_SIZE, PteKind::Pitch);
            memory_manager.map(UNIFORM_PA, UNIFORM_VA, PAGE_SIZE, PteKind::Pitch);
            physical.write_untracked(CODE_PA, &Self::code());
            physical.write_untracked(POOL_PA, &[0x11; 0x40]);
            physical.write_untracked(UNIFORM_PA, &[0x22; 0x100]);

            let mut buffer_cache =
                crate::memory::BufferCache::new(buffer_renderer, Arc::clone(&physical), buffer_ctx);
            let mut buffer_manager = BufferManager::new();
            buffer_manager.set_graphics_uniform_buffer(
                &mut buffer_cache,
                &memory_manager,
                0,
                3,
                UNIFORM_VA,
                0x100,
            );

            Self {
                cache: ShaderCache::new(ctx, renderer),
                physical,
                memory_manager,
                buffer_manager,
                _cache_dir: cache_dir,
            }
        }

        /// A vertex shader that does nothing.
        fn code() -> Vec<u8> {
            const SCHEDULING: u64 = 0x001f_c400_fe20_07f6;
            const EXIT: u64 = 0xe300_0000_0007_000f;

            let mut code = [0u64; 14];
            code[0] = 1 | (1 << 10); // Header
            code[10..].copy_from_slice(&[SCHEDULING, EXIT, EXIT, EXIT]);
            code.map(u64::to_le_bytes).concat()
        }

        fn pool_state() -> GpuChannelPoolState {
            GpuChannelPoolState::new(POOL_VA, 1, 0)
        }

        fn input(&self, addresses: ShaderAddresses) -> GraphicsTranslation {
            GraphicsTranslation {
                capabilities: default_capabilities(),
                pool_state: Self::pool_state(),
                graphics_state: GpuChannelGraphicsState::default(),
                addresses,
                sampler_pool_maximum_id: 0,
                pipeline: None,
                transform_feedback_descriptors: None,
                buffer_manager: Arc::new(self.buffer_manager.clone_uniform_binding_state()),
                is_ampere: false,
                ampere_root_table: None,
            }
        }

        fn job(&self) -> AsyncGraphicsJob {
            let input = self.input(Self::ADDRESSES);
            let memory =
                GraphicsMemorySnapshot::capture(&input, &self.memory_manager, &mut None).unwrap();
            AsyncGraphicsJob {
                key: Self::key(0),
                input,
                memory,
            }
        }

        fn key(spec_hash: u64) -> AsyncGraphicsKey {
            AsyncGraphicsKey {
                addresses: Self::ADDRESSES,
                spec_hash,
            }
        }

        /// What a draw does that may be skipped.
        fn try_get(
            &mut self,
            graphics_state: &GpuChannelGraphicsState,
            addresses: ShaderAddresses,
            spec_hash: u64,
        ) -> Option<Arc<CachedShaderProgram>> {
            self.cache.try_get_graphics_shader_async(
                &default_capabilities(),
                &Self::pool_state(),
                graphics_state,
                addresses,
                spec_hash,
                0,
                None,
                &self.buffer_manager,
                &self.memory_manager,
                &|_, _| 0,
                false,
                None,
            )
        }

        /// Repeats the draw until it is not skipped anymore.
        fn wait_for_program(
            &mut self,
            graphics_state: &GpuChannelGraphicsState,
            spec_hash: u64,
        ) -> Arc<CachedShaderProgram> {
            let deadline = Instant::now() + Duration::from_secs(60);
            loop {
                let program = self.try_get(graphics_state, Self::ADDRESSES, spec_hash);
                if let Some(program) = program {
                    return program;
                }
                assert_eq!(self.cache.async_in_flight.len(), 1);
                assert!(Instant::now() < deadline, "never compiled");
                std::thread::sleep(Duration::from_millis(1));
            }
        }

        /// Another one that does nothing either, of the same size.
        fn other_code() -> Vec<u8> {
            const NOP: u64 = 0x50b0_0000_0007_0f00;

            let mut code = Self::code();
            code[11 * 8..12 * 8].copy_from_slice(&NOP.to_le_bytes());
            code
        }

        /// What a draw does that must not be skipped.
        fn get(
            &mut self,
            addresses: ShaderAddresses,
            transform_feedback: Option<&[TransformFeedbackDescriptor]>,
        ) -> Arc<CachedShaderProgram> {
            self.cache.get_graphics_shader(
                &default_capabilities(),
                &Self::pool_state(),
                &GpuChannelGraphicsState::default(),
                addresses,
                0,
                None,
                transform_feedback.map(<[_]>::to_vec),
                &self.buffer_manager,
                &self.memory_manager,
                &|_, _| 0,
                false,
                None,
            )
        }

        /// What a draw does before that.
        fn find_used(
            &mut self,
            transform_feedback: Option<&[TransformFeedbackDescriptor]>,
        ) -> Option<Arc<CachedShaderProgram>> {
            self.cache.find_used_graphics_shader(
                &default_capabilities(),
                &Self::pool_state(),
                &GpuChannelGraphicsState::default(),
                &Self::ADDRESSES,
                transform_feedback,
                &self.memory_manager,
                &|_, _| 0,
            )
        }

        /// Adds programs for the same code but other state.
        fn add_other_variants(&mut self, count: usize) {
            let state = GpuChannelGraphicsState {
                depth_mode: true,
                ..GpuChannelGraphicsState::default()
            };
            let variants = self.cache.gp_programs.entry(Self::ADDRESSES).or_default();
            for _ in 0..count {
                variants.insert(&Arc::new(CachedShaderProgram::new(
                    Arc::new(MockProgram),
                    ShaderSpecializationState::new_graphics(&state, None, None),
                    (0..=SHADER_STAGES).map(|_| None).collect(),
                )));
            }
        }
    }

    /// Programs are translated for what the draw had, whatever the guest does with
    /// the memory after it.
    #[test]
    fn async_translation_reads_the_memory_as_of_the_draw() {
        let fx = AsyncFixture::new();
        let AsyncGraphicsJob { memory, .. } = fx.job();
        fx.physical.write_untracked(CODE_PA, &[0xFF; 0x1000]);
        fx.physical.write_untracked(POOL_PA, &[0xFF; 0x1000]);
        fx.physical.write_untracked(UNIFORM_PA, &[0xFF; 0x1000]);

        let (copy, incomplete) = memory.into_memory_manager();
        let code = AsyncFixture::code();
        assert_eq!(copy.get_span(CODE_VA, code.len(), true), code);
        assert_eq!(copy.get_span(POOL_VA, 0x40, false), [0x11; 0x40]);
        // Constant buffers are read through their physical addresses.
        let uniform_address = fx.buffer_manager.get_graphics_uniform_buffer_address(0, 3);
        assert_eq!(uniform_address, UNIFORM_PA);
        let mut uniforms = [0u8; 0x100];
        copy.physical().read(uniform_address, &mut uniforms);
        assert_eq!(uniforms, [0x22; 0x100]);
        // The guest has nothing there either.
        assert!(!copy.is_mapped(CODE_VA + PAGE_SIZE));
        assert!(!incomplete.load(Ordering::Relaxed));
    }

    #[test]
    fn async_translation_notices_memory_that_was_not_copied() {
        let fx = AsyncFixture::new();
        let is_noticed = |read: &dyn Fn(&MemoryManager)| {
            let (copy, incomplete) = fx.job().memory.into_memory_manager();
            read(&copy);
            incomplete.load(Ordering::Relaxed)
        };

        assert!(!is_noticed(&|_| {}));
        // Code beyond the copied window.
        assert!(is_noticed(&|copy| {
            let _ = copy.get_span(CODE_VA + GraphicsMemorySnapshot::CODE_WINDOW, 8, true);
        }));
        assert!(is_noticed(&|copy| {
            let _ = copy.get_span(CODE_VA - 8, 8, true);
        }));
        // Memory after the bound part of the constant buffer.
        assert!(is_noticed(&|copy| {
            copy.physical().read(UNIFORM_PA + 0xF8, &mut [0; 0x10]);
        }));
        // Memory that nothing should need.
        assert!(is_noticed(&|copy| {
            copy.physical().read(0, &mut [0; 8]);
        }));
    }

    #[test]
    fn async_translation_needs_code() {
        let fx = AsyncFixture::new();
        let input = fx.input(ShaderAddresses {
            fragment: 0x4000_0000,
            ..AsyncFixture::ADDRESSES
        });
        let memory = GraphicsMemorySnapshot::capture(&input, &fx.memory_manager, &mut None);
        assert!(memory.is_none());
    }

    #[test]
    fn waiting_async_translations_share_the_texture_pool() {
        let fx = AsyncFixture::new();
        let input = fx.input(AsyncFixture::ADDRESSES);
        let mut texture_pool = None;
        let mut capture = || {
            GraphicsMemorySnapshot::capture(&input, &fx.memory_manager, &mut texture_pool).unwrap();
            Arc::clone(texture_pool.as_ref().unwrap())
        };

        let first = capture();
        assert!(Arc::ptr_eq(&first, &capture()));
        fx.physical.write_untracked(POOL_PA, &[0x33; 0x20]);
        let changed = capture();
        assert!(!Arc::ptr_eq(&first, &changed));
        assert_eq!(first[..0x20], [0x11; 0x20]);
        assert_eq!(changed[..0x20], [0x33; 0x20]);
    }

    #[test]
    fn async_pool_runs_every_job() {
        let fx = AsyncFixture::new();
        let (done, finished) = mpsc::channel();
        let pool = AsyncGraphicsPool::new(move |job: AsyncGraphicsJob, _| {
            let _ = done.send(job.key.spec_hash);
        })
        .unwrap();
        for spec_hash in 0..20 {
            let job = AsyncGraphicsJob {
                key: AsyncFixture::key(spec_hash),
                ..fx.job()
            };
            assert!(pool.submit(job).is_ok());
        }

        let mut keys: Vec<u64> = (0..20)
            .map(|_| finished.recv_timeout(Duration::from_secs(60)).unwrap())
            .collect();
        keys.sort_unstable();
        assert_eq!(keys, Vec::from_iter(0..20));
    }

    #[test]
    fn async_pool_refuses_jobs_once_full_and_drops_them_when_stopped() {
        use std::sync::atomic::AtomicUsize;

        let fx = AsyncFixture::new();
        // Number of started and finished jobs.
        let counts = Arc::new((AtomicUsize::new(0), AtomicUsize::new(0)));
        let worker_counts = Arc::clone(&counts);
        let pool = AsyncGraphicsPool::new(move |_, cancel| {
            worker_counts.0.fetch_add(1, Ordering::Relaxed);
            while !cancel.load(Ordering::Acquire) {
                std::thread::sleep(Duration::from_millis(1));
            }
            worker_counts.1.fetch_add(1, Ordering::Relaxed);
        })
        .unwrap();
        let threads = pool.workers.len();
        assert!((1..=4).contains(&threads));

        let mut accepted = 0;
        let refused = loop {
            let job = AsyncGraphicsJob {
                key: AsyncFixture::key(accepted as u64),
                input: fx.input(AsyncFixture::ADDRESSES),
                memory: GraphicsMemorySnapshot::default(),
            };
            match pool.submit(job) {
                Ok(()) => accepted += 1,
                Err(job) => break job,
            }
            assert!(accepted <= ASYNC_GRAPHICS_QUEUE_CAPACITY + threads);
        };
        assert!(accepted >= ASYNC_GRAPHICS_QUEUE_CAPACITY);
        assert_eq!(refused.key, AsyncFixture::key(accepted as u64));

        drop(pool);
        let started = counts.0.load(Ordering::Relaxed);
        assert!(started <= threads);
        assert_eq!(counts.1.load(Ordering::Relaxed), started);
        // The threads are gone, and what they owned with them.
        assert_eq!(Arc::strong_count(&counts), 1);
    }

    #[test]
    fn async_programs_are_prewarmed_before_they_are_published() {
        let renderer = MockRenderer;
        let fx = AsyncFixture::new();
        let cancel = AtomicBool::new(false);
        let run = |job, save| {
            PREWARMED.take();
            ShaderCache::<MockRenderer>::run_async_graphics_job(&renderer, job, save, &cancel)
        };

        let compiled = run(fx.job(), true).unwrap();
        assert_eq!(PREWARMED.take(), [1]);
        let stage = compiled.program.shaders[1].as_ref().unwrap();
        assert!(AsyncFixture::code().starts_with(stage.code.as_ref().unwrap()));
        assert!(compiled.to_save.is_some());

        let mut job = fx.job();
        job.input.pipeline = Some(ProgramPipelineState {
            samples_count: 4,
            ..crate::engine::threed::state_updater::default_pipeline_state()
        });
        let compiled = run(job, false).unwrap();
        assert_eq!(PREWARMED.take(), [4]);
        assert!(compiled.to_save.is_none());

        // Translated with memory that is not what the guest had.
        let mut job = fx.job();
        job.memory.regions.clear();
        assert!(run(job, true).is_none());
        assert_eq!(PREWARMED.take(), [] as [u32; 0]);

        cancel.store(true, Ordering::Release);
        assert!(run(fx.job(), true).is_none());
        assert_eq!(PREWARMED.take(), [] as [u32; 0]);
    }

    /// Translating the part that was copied would panic, which ends the process in
    /// release builds.
    #[test]
    fn programs_that_are_too_large_to_copy_are_not_translated_in_the_background() {
        const NOP: u64 = 0x50b0_0000_0007_0f00;
        const LARGE_CODE_PA: u64 = 0x4_0000;
        const COPIED_BYTES: usize = GraphicsMemorySnapshot::CODE_WINDOW as usize;

        let mut fx = AsyncFixture::new();
        // Insert enough instructions to end after what is copied.
        let mut code = AsyncFixture::code();
        let end = code.split_off(0x50);
        let nops = [&end[..8], &NOP.to_le_bytes().repeat(3)].concat();
        code.extend(nops.repeat(COPIED_BYTES / nops.len() + 1));
        code.extend(end);
        fx.physical.write_untracked(LARGE_CODE_PA, &code);
        let size = (code.len() as u64 + PAGE_MASK) & !PAGE_MASK;
        fx.memory_manager
            .map(LARGE_CODE_PA, CODE_VA, size, PteKind::Pitch);

        let compiled = ShaderCache::<MockRenderer>::run_async_graphics_job(
            &MockRenderer,
            fx.job(),
            true,
            &AtomicBool::new(false),
        );
        assert!(compiled.is_none());

        // The GPU thread takes over.
        let state = GpuChannelGraphicsState::default();
        assert!(fx.try_get(&state, AsyncFixture::ADDRESSES, 1).is_none());
        let program = fx.wait_for_program(&state, 1);
        let stage = program.shaders[1].as_ref().unwrap();
        assert!(stage.code.as_ref().unwrap().len() > COPIED_BYTES);
    }

    #[test]
    fn async_program_is_used_once_it_was_compiled() {
        let mut fx = AsyncFixture::new();
        let state = GpuChannelGraphicsState::default();

        // Draws are skipped, but only the first one queues the program.
        assert!(fx.try_get(&state, AsyncFixture::ADDRESSES, 1).is_none());
        assert_eq!(
            fx.cache.async_in_flight,
            HashSet::from([AsyncFixture::key(1)])
        );
        let program = fx.wait_for_program(&state, 1);
        assert!(fx.cache.async_in_flight.is_empty());
        assert_eq!(fx.cache.programs_to_save_queue.len(), 1);

        // Every way to look it up leads to the same program.
        let used = fx.cache.find_used_graphics_shader(
            &default_capabilities(),
            &AsyncFixture::pool_state(),
            &state,
            &AsyncFixture::ADDRESSES,
            None,
            &fx.memory_manager,
            &|_, _| 0,
        );
        assert!(used.is_some_and(|used| Arc::ptr_eq(&used, &program)));
        let synchronous = fx.cache.get_graphics_shader(
            &default_capabilities(),
            &AsyncFixture::pool_state(),
            &state,
            AsyncFixture::ADDRESSES,
            0,
            None,
            None,
            &fx.buffer_manager,
            &fx.memory_manager,
            &|_, _| 0,
            false,
            None,
        );
        assert!(Arc::ptr_eq(&synchronous, &program));

        // Including the same code at another address.
        let other_va = CODE_VA + 0x40_0000;
        fx.memory_manager
            .map(CODE_PA, other_va, PAGE_SIZE, PteKind::Pitch);
        let moved = ShaderAddresses {
            vertex_b: other_va,
            ..AsyncFixture::ADDRESSES
        };
        let same = fx.try_get(&state, moved, 1);
        assert!(same.is_some_and(|same| Arc::ptr_eq(&same, &program)));
        assert!(fx.cache.async_in_flight.is_empty());
        assert_eq!(fx.cache.programs_to_save_queue.len(), 1);
    }

    /// A small draw may have compiled the program in the meantime.
    #[test]
    fn async_program_is_dropped_if_there_is_one_already() {
        let mut fx = AsyncFixture::new();
        let compile = |fx: &AsyncFixture| {
            ShaderCache::<MockRenderer>::run_async_graphics_job(
                &MockRenderer,
                fx.job(),
                true,
                &AtomicBool::new(false),
            )
            .unwrap()
        };

        let first = compile(&fx);
        let expected = Arc::clone(&first.program);
        let first = fx.cache.add_async_graphics(AsyncFixture::ADDRESSES, first);
        assert!(Arc::ptr_eq(&first, &expected));
        let second = compile(&fx);
        let second = fx.cache.add_async_graphics(AsyncFixture::ADDRESSES, second);
        assert!(Arc::ptr_eq(&second, &expected));

        let variants = &fx.cache.gp_programs[&AsyncFixture::ADDRESSES];
        assert_eq!(variants.programs.len(), 1);
        assert_eq!(fx.cache.programs_to_save_queue.len(), 1);
    }

    #[test]
    fn programs_that_failed_in_the_background_are_compiled_right_away() {
        let mut fx = AsyncFixture::new();
        let state = GpuChannelGraphicsState::default();
        fx.cache.async_in_flight.insert(AsyncFixture::key(1));
        fx.cache.async_ready.lock().push(AsyncGraphicsResult {
            key: AsyncFixture::key(1),
            program: None,
        });

        // Not seen before the flag is set.
        assert!(fx.try_get(&state, AsyncFixture::ADDRESSES, 1).is_none());
        fx.cache.async_ready_flag.store(true, Ordering::Release);
        assert!(fx.try_get(&state, AsyncFixture::ADDRESSES, 1).is_some());
        assert!(fx.cache.async_in_flight.is_empty());
        assert!(fx.cache.async_pool.is_none());
    }

    /// Otherwise, draws whose state changes every frame would never be visible.
    #[test]
    fn programs_with_many_variants_are_compiled_right_away() {
        let state = GpuChannelGraphicsState::default();

        let mut fx = AsyncFixture::new();
        fx.add_other_variants(MAX_ASYNC_GRAPHICS_VARIANTS - 1);
        assert!(fx.try_get(&state, AsyncFixture::ADDRESSES, 1).is_none());

        let mut fx = AsyncFixture::new();
        fx.add_other_variants(MAX_ASYNC_GRAPHICS_VARIANTS);
        assert!(fx.try_get(&state, AsyncFixture::ADDRESSES, 1).is_some());
        assert!(fx.cache.async_in_flight.is_empty());
    }

    /// The guest may replace the code while a program is being compiled from it.
    #[test]
    fn async_programs_are_not_used_for_code_that_was_replaced_meanwhile() {
        let mut fx = AsyncFixture::new();
        let state = GpuChannelGraphicsState::default();
        let compiled = ShaderCache::<MockRenderer>::run_async_graphics_job(
            &MockRenderer,
            fx.job(),
            true,
            &AtomicBool::new(false),
        )
        .unwrap();
        let outdated = Arc::clone(&compiled.program);
        fx.physical
            .write_untracked(CODE_PA, &AsyncFixture::other_code());
        fx.cache.async_in_flight.insert(AsyncFixture::key(0));
        fx.cache.async_ready.lock().push(AsyncGraphicsResult {
            key: AsyncFixture::key(0),
            program: Some(compiled),
        });
        fx.cache.async_ready_flag.store(true, Ordering::Release);

        // Another program is compiled, for the code that is there now.
        assert!(fx.try_get(&state, AsyncFixture::ADDRESSES, 0).is_none());
        assert_eq!(fx.cache.async_in_flight.len(), 1);
        let program = fx.wait_for_program(&state, 0);
        assert!(!Arc::ptr_eq(&program, &outdated));

        // The guest may also go back to the previous code.
        fx.physical.write(CODE_PA, &AsyncFixture::code());
        let program = fx.try_get(&state, AsyncFixture::ADDRESSES, 0);
        assert!(program.is_some_and(|program| Arc::ptr_eq(&program, &outdated)));
    }

    // -----------------------------------------------------------------------
    // Graphics programs by address
    // -----------------------------------------------------------------------

    /// Games load other shaders to the same address all the time.
    #[test]
    fn graphics_programs_are_only_used_for_the_code_they_were_compiled_from() {
        const OTHER_PA: u64 = 0x4_0000;

        let mut fx = AsyncFixture::new();
        let is_used = |fx: &mut AsyncFixture, program: &Arc<CachedShaderProgram>| {
            fx.find_used(None)
                .is_some_and(|used| Arc::ptr_eq(&used, program))
        };
        let first = fx.get(AsyncFixture::ADDRESSES, None);
        assert!(is_used(&mut fx, &first));

        // Written by an engine, which memory tracking does not notice.
        let generation = fx.memory_manager.graphics_code_generation();
        fx.physical
            .write_untracked(CODE_PA, &AsyncFixture::other_code());
        assert_ne!(fx.memory_manager.graphics_code_generation(), generation);
        assert!(fx.find_used(None).is_none());
        let second = fx.get(AsyncFixture::ADDRESSES, None);
        assert!(!Arc::ptr_eq(&second, &first));

        // Written by the guest. Both programs are still there.
        for (code, program) in [
            (AsyncFixture::code(), &first),
            (AsyncFixture::other_code(), &second),
            (AsyncFixture::code(), &first),
        ] {
            let generation = fx.memory_manager.graphics_code_generation();
            fx.physical.write(CODE_PA, &code);
            assert_ne!(fx.memory_manager.graphics_code_generation(), generation);
            assert!(is_used(&mut fx, program));
        }

        // Replaced without writing to it.
        fx.physical
            .write_untracked(OTHER_PA, &AsyncFixture::other_code());
        for (pa, program) in [(OTHER_PA, &second), (CODE_PA, &first)] {
            let generation = fx.memory_manager.graphics_code_generation();
            fx.memory_manager
                .map(pa, CODE_VA, PAGE_SIZE, PteKind::Pitch);
            assert_ne!(fx.memory_manager.graphics_code_generation(), generation);
            assert!(is_used(&mut fx, program));
        }

        // Nothing changes by itself, so that draws do not have to ask again.
        let generation = fx.memory_manager.graphics_code_generation();
        assert!(is_used(&mut fx, &first));
        fx.physical.write(UNIFORM_PA, &[0x33; 0x100]);
        fx.physical.write_untracked(POOL_PA, &[0x33; 0x40]);
        assert_eq!(fx.memory_manager.graphics_code_generation(), generation);
    }

    /// The previous contents of a page may be back before the next draw.
    #[test]
    fn graphics_programs_survive_writes_of_the_same_code() {
        let mut fx = AsyncFixture::new();
        let program = fx.get(AsyncFixture::ADDRESSES, None);
        fx.physical.write(CODE_PA, &AsyncFixture::code());
        // Next to the code, but on the same page.
        fx.physical.write_untracked(CODE_PA + 0x800, &[1; 8]);
        let used = fx.find_used(None);
        assert!(used.is_some_and(|used| Arc::ptr_eq(&used, &program)));
        assert_eq!(
            fx.cache.gp_programs[&AsyncFixture::ADDRESSES]
                .programs
                .len(),
            1
        );
    }

    #[test]
    fn mesh_programs_are_only_used_for_the_code_they_were_compiled_from() {
        let mut fx = AsyncFixture::new();
        let state = GpuChannelGraphicsState::default();
        let key = AmpereMeshKey {
            task_va: 0,
            mesh_va: CODE_VA,
            gs_sph_va: 0,
            frag_va: 0,
            mesh_shader_a: 0,
            mesh_shader_b: 0,
            mesh_init_shader: 0,
        };
        let compile = |code: Vec<u8>| {
            let mut shaders: Vec<_> = (0..=SHADER_STAGES).map(|_| None).collect();
            shaders[1] = Some(CachedShaderStage::new(None, Some(code), None));
            Arc::new(CachedShaderProgram::new(
                Arc::new(MockProgram),
                ShaderSpecializationState::new_graphics(&state, None, None),
                shaders,
            ))
        };
        let find = |fx: &mut AsyncFixture| {
            fx.cache.find_used_ampere_mesh_shader(
                &default_capabilities(),
                &AsyncFixture::pool_state(),
                &state,
                &key,
                &fx.memory_manager,
                &|_, _| 0,
            )
        };

        let first = compile(AsyncFixture::code());
        fx.cache
            .insert_current_mesh_shader(key, &first, &fx.memory_manager);
        assert!(find(&mut fx).is_some_and(|used| Arc::ptr_eq(&used, &first)));

        fx.physical
            .write_untracked(CODE_PA, &AsyncFixture::other_code());
        assert!(find(&mut fx).is_none());
        let second = compile(AsyncFixture::other_code());
        fx.cache
            .insert_current_mesh_shader(key, &second, &fx.memory_manager);
        assert!(find(&mut fx).is_some_and(|used| Arc::ptr_eq(&used, &second)));

        fx.physical.write(CODE_PA, &AsyncFixture::code());
        assert!(find(&mut fx).is_some_and(|used| Arc::ptr_eq(&used, &first)));

        // One that is outdated by the time it is added is not used for the next draw.
        let generation = fx.memory_manager.graphics_code_generation();
        let outdated = compile(AsyncFixture::other_code());
        fx.cache
            .insert_current_mesh_shader(key, &outdated, &fx.memory_manager);
        assert_ne!(fx.memory_manager.graphics_code_generation(), generation);
        assert!(find(&mut fx).is_some_and(|used| Arc::ptr_eq(&used, &first)));
    }

    #[test]
    fn transform_feedback_programs_do_not_alias_others() {
        let feedback = |stride| {
            let mut locations = [0; 32];
            locations[0] = 0x1F1E_1D1C; // Position
            let unused = TransformFeedbackDescriptor::new(0, 0, 0, [0; 32]);
            let mut descriptors = [unused; 4];
            descriptors[0] = TransformFeedbackDescriptor::new(0, stride, 4, locations);
            descriptors
        };
        let (narrow, wide) = (feedback(16), feedback(32));
        let all = [None, Some(&narrow[..]), Some(&wide[..])];

        let mut fx = AsyncFixture::new();
        let programs = all.map(|descriptors| {
            assert!(fx.find_used(descriptors).is_none());
            fx.get(AsyncFixture::ADDRESSES, descriptors)
        });
        for (index, program) in programs.iter().enumerate() {
            assert!(
                programs[..index]
                    .iter()
                    .all(|other| !Arc::ptr_eq(other, program))
            );
        }

        // The code is the same in another place, so this goes by its hash.
        let other_va = CODE_VA + 0x40_0000;
        fx.memory_manager
            .map(CODE_PA, other_va, PAGE_SIZE, PteKind::Pitch);
        let moved = ShaderAddresses {
            vertex_b: other_va,
            ..AsyncFixture::ADDRESSES
        };
        for (descriptors, program) in all.into_iter().zip(&programs) {
            let used = fx.find_used(descriptors);
            assert!(used.is_some_and(|used| Arc::ptr_eq(&used, program)));
            assert!(Arc::ptr_eq(&fx.get(moved, descriptors), program));
        }
    }

    #[test]
    fn transform_feedback_is_compared_by_what_programs_depend_on() {
        let new = TransformFeedbackDescriptor::new;
        let is_equal = |a: &[TransformFeedbackDescriptor], b: &[TransformFeedbackDescriptor]| {
            ShaderCache::<MockRenderer>::is_transform_feedback_equal(Some(a), Some(b))
        };
        let locations = [0x0302_0100; 32];
        let reference = [new(0, 16, 4, locations)];

        assert!(is_equal(&reference, &reference));
        assert!(!is_equal(&reference, &[new(1, 16, 4, locations)]));
        assert!(!is_equal(&reference, &[new(0, 32, 4, locations)]));
        assert!(!is_equal(&reference, &[new(0, 16, 3, locations)]));
        assert!(!is_equal(&reference, &[new(0, 16, 4, [0; 32])]));
        assert!(!is_equal(&reference, &[]));
        // Locations after the last varying and buffers without any do not matter.
        let mut other_locations = [0; 32];
        other_locations[0] = locations[0];
        assert!(is_equal(&reference, &[new(0, 16, 4, other_locations)]));
        assert!(is_equal(
            &[new(0, 16, 0, locations)],
            &[new(1, 4, 0, [0; 32])]
        ));

        let is_equal = ShaderCache::<MockRenderer>::is_transform_feedback_equal;
        assert!(is_equal(None, None));
        assert!(!is_equal(None, Some(&reference)));
        assert!(!is_equal(Some(&reference), None));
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
        assert!(is_code_equal(&None, &accessor));
    }

    #[test]
    fn is_code_equal_matching() {
        let data = vec![0xDE, 0xAD, 0xBE, 0xEF];
        let stage = CachedShaderStage::new(None, Some(data.clone()), None);
        let accessor = ShaderCodeAccessor::from_bytes(data);
        assert!(is_code_equal(&Some(stage), &accessor));
    }

    #[test]
    fn is_code_equal_mismatching() {
        let stage = CachedShaderStage::new(None, Some(vec![1, 2, 3]), None);
        let accessor = ShaderCodeAccessor::from_bytes(vec![4, 5, 6]);
        assert!(!is_code_equal(&Some(stage), &accessor));
    }

    #[test]
    fn is_code_equal_prefix_matches_larger_mapped_buffer() {
        let code = vec![0xDE, 0xAD, 0xBE, 0xEF];
        let stage = CachedShaderStage::new(None, Some(code), None);
        // Simulate a guest GPU memory mapping larger than the shader itself.
        let accessor = ShaderCodeAccessor::from_bytes(vec![0xDE, 0xAD, 0xBE, 0xEF, 0x00, 0x11]);
        assert!(is_code_equal(&Some(stage), &accessor));
    }

    #[test]
    fn is_code_equal_no_code_in_stage() {
        let stage = CachedShaderStage::new(None, None, None);
        let accessor = ShaderCodeAccessor::from_bytes(vec![1, 2]);
        assert!(is_code_equal(&Some(stage), &accessor));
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

    #[test]
    fn create_graphics_program_strips_cb1_and_shares_code_arc_with_program_to_save() {
        let code: Arc<[u8]> = Arc::from([0x10u8, 0x20, 0x30, 0x40, 0x50, 0x60, 0x70, 0x80]);
        let cb1 = vec![0xAA, 0xBB, 0xCC, 0xDD];
        let spec = ShaderSpecializationState::new_graphics(
            &GpuChannelGraphicsState::default(),
            None,
            None,
        );
        let translated = TranslatedGraphics {
            sources: Vec::new(),
            info: ShaderInfoBuilder::new(Capabilities::default(), false, false).build(None, false),
            vertex_as_compute: None,
            geometry_as_compute: None,
            specialization_state: spec,
            shaders: vec![
                None,
                Some(CachedShaderStage::new_shared(
                    None,
                    Some(Arc::clone(&code)),
                    Some(cb1.clone()),
                )),
                None,
                None,
                None,
                None,
            ],
        };
        let (program, to_save) =
            create_graphics_program(&MockRenderer, translated, true, TargetApi::Vulkan);
        let to_save = to_save.expect("ProgramToSave built when save=true");

        let live_stage = program.shaders[1].as_ref().unwrap();
        let save_stage = to_save.shaders[1].as_ref().unwrap();
        assert!(
            live_stage.cb1_data.is_none(),
            "long-lived CachedShaderProgram stage must strip cb1_data"
        );
        assert_eq!(save_stage.cb1_data.as_deref(), Some(cb1.as_slice()));
        assert!(
            Arc::ptr_eq(live_stage.code.as_ref().unwrap(), &code),
            "live stage must share original code Arc"
        );
        assert!(
            Arc::ptr_eq(save_stage.code.as_ref().unwrap(), &code),
            "ProgramToSave stage must share code Arc without copying"
        );
    }
}
