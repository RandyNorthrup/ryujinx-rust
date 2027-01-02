// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! The host GPU executor: the real graphics stack behind `nvdrv`'s
//! [`GpuChannelBackend`] seam, driven by a dedicated GPU thread.
//!
//! Owns one [`GpuContext`] over the selected backend renderer, the shared
//! [`GPFifoDevice`] queue, and the channel / address-space tables the
//! nv device files allocate through the trait. The `GPU.MainThread` loop
//! mirrors C#'s render-thread gpuLoop (`Ryujinx/Headless/Windows/
//! WindowBase.cs` `Render()`): `SetGpuThread`, then
//! `WaitFifo -> ProcessFrame (DispatchCalls)` until stopped -- so pushbuffer
//! methods (engine semaphore releases, syncpoint actions) execute exactly
//! when their words are processed, off the guest ioctl threads, and fences
//! signal for real through the shared
//! [`SynchronizationManager`](ryujinx_graphics_gpu::synchronization::SynchronizationManager).
//!
//! Backend selection ([`start`]): the real [`VulkanRenderer`] when the host
//! supports it (the C# default backend), the record-not-render
//! [`NullRenderer`] otherwise or when `RYUJINX_RENDERER=null` requests it.
//! Every renderer call happens on the GPU thread -- the C#
//! `BackendThreading.Off` configuration; the `ThreadedRenderer` wrapper
//! becomes necessary only when another thread must issue backend work (e.g. a
//! presentation window).
//!
//! One guest process is supported (the executor runs a single application),
//! registered under `GUEST_PID`; C# keys the physical-memory registry by
//! the owning process pid, which for a single-process executor collapses to a
//! constant.

use std::collections::HashMap;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

use parking_lot::{Mutex, RwLock};
use ryujinx_common::configuration::DirtyHacks;
use ryujinx_cpu::GuestMemoryView;
use ryujinx_graphics_gal::multithreading::ThreadedRenderer;
use ryujinx_graphics_gal::{BackendRenderer, Format, ImageCrop, Renderer};
use ryujinx_graphics_gpu::engine::channel_context::ChannelProcessorContext;
use ryujinx_graphics_gpu::engine::gpfifo::gpfifo_class::GPFifoClass;
use ryujinx_graphics_gpu::engine::gpfifo::gpfifo_device::{
    FifoProcessor, FifoSession, GPFifoDevice, contain_panic,
};
use ryujinx_graphics_gpu::engine::gpfifo::gpfifo_processor::GPFifoProcessor;
use ryujinx_graphics_gpu::gpu_channel::GpuChannel;
use ryujinx_graphics_gpu::gpu_context::GpuContext;
use ryujinx_graphics_gpu::memory::{MemoryManager, PteKind};
use ryujinx_graphics_gpu::null_renderer::NullRenderer;
use ryujinx_graphics_gpu::synchronization::HostSyncFlags;
pub use ryujinx_graphics_gpu::{GraphicsConfig, VramUsageMode};
use ryujinx_graphics_opengl::GlRenderer;
use ryujinx_graphics_vulkan::{VulkanRenderer, VulkanWindow};
use ryujinx_horizon::services::gpu_backend::{
    DisplayFrameRequest, GpuChannelBackend, GpuChannelSubmitter,
};
use ryujinx_horizon::services::syncpoints::GpuSyncpoints;

use crate::gpu_memory::GuestCpuMemory;
use crate::gpu_syncpoints::GpuBackedSyncpoints;
use crate::host1x::Host1xExecutor;

/// The single guest process's id in the GPU physical-memory registry.
const GUEST_PID: u64 = 1;

/// Maps Switch `SurfaceFlinger` `ColorFormat` (64-bit `NvColorFormat` at
/// `Surfaces[0] + 0x08`) to the GAL [`Format`] and bytes-per-pixel.
///
/// Mirrors C# `SurfaceFlinger.ConvertColorFormat` (`SurfaceFlinger.cs:489-504`).
const fn map_display_color_format(color_format: u64) -> (Format, u8) {
    // Matches C# `ColorFormat` (`NvColorFormat.cs`):
    // A8B8G8R8 = (0x1 << 32) | (0x053 << 16) | (0x21 << 8) | 32
    // X8B8G8R8 = (0x1 << 32) | (0xa53 << 16) | (0x21 << 8) | 32
    const A8B8G8R8_SRGB: u64 = (0x2 << 32) | (0x053 << 16) | (0x21 << 8) | 32;
    const R5G6B5: u64 = (0x1 << 32) | (0xa88 << 16) | (0x12 << 8) | 16;
    const A8R8G8B8: u64 = (0x1 << 32) | (0x0d1 << 16) | (0x21 << 8) | 32;
    const A4B4G4R4: u64 = (0x1 << 32) | (0x053 << 16) | (0x15 << 8) | 16;

    match color_format {
        A8B8G8R8_SRGB => (Format::R8G8B8A8Srgb, 4),
        R5G6B5 => (Format::B5G6R5Unorm, 2),
        A8R8G8B8 => (Format::B8G8R8A8Unorm, 4),
        A4B4G4R4 => (Format::R4G4B4A4Unorm, 2),
        // A8B8G8R8, X8B8G8R8, and any unknown format default to RGBA8.
        _ => (Format::R8G8B8A8Unorm, 4),
    }
}

/// The backend-erased executor surface `application` boot consumes.
///
/// The channel backend seam plus the syncpoint seam and shutdown (C# reaches
/// the same members through the `IRenderer`-agnostic `GpuContext`).
pub trait GpuExecutorHandle: GpuChannelBackend + Send + Sync + std::fmt::Debug {
    /// The syncpoint seam for `nvdrv` (see [`GpuExecutor::syncpoints`]).
    fn syncpoints(&self) -> Arc<dyn GpuSyncpoints>;
    /// Number of frames presented through the host GPU window so far.
    fn presented_frames(&self) -> u64;
    /// Microsecond presentation timestamps relative to GPU executor start
    /// (populated once [`stop`](Self::stop) joins `GPU.MainThread`).
    fn frame_timestamps_us(&self) -> Vec<u64> {
        Vec::new()
    }
    /// The resolution scale frames are currently rendered at, which automatic
    /// tuning and Native 4K change while the title runs.
    fn effective_res_scale(&self) -> f32;
    /// Stop the GPU thread and wait for it to exit.
    fn stop(&self);
}

/// Configure a pre-created [`VulkanRenderer`] (or fall back to [`NullRenderer`]
/// on error) and start `GPU.MainThread` with `config`.
///
/// Allows frontends to overlap expensive Vulkan loader / driver initialization
/// with ROM and firmware loading, reducing cold and warm boot latency.
/// Hardware-derived optimal graphics settings produced by [`recommend_hardware_auto_tune`]
/// or [`probe_hardware_auto_tune`].
#[allow(clippy::struct_excessive_bools)]
#[derive(Debug, Clone)]
pub struct HardwareAutoTuneRecommendation {
    /// Detected GPU renderer name (or `"Unknown GPU"` when Vulkan is unavailable).
    pub gpu_name: String,
    /// Detected primary `DEVICE_LOCAL` VRAM budget in MiB (`0` when unknown).
    pub vram_budget_mib: u64,
    /// Whether `VK_EXT_graphics_pipeline_library` is supported.
    pub gpl_supported: bool,
    /// Detected host CPU logical threads.
    pub cpu_threads: usize,
    /// Recommended VRAM texture-cache eviction policy.
    pub vram_usage_mode: VramUsageMode,
    /// Recommended initial internal resolution scale (`0.75`, `1.0`, `1.5`, or `2.0`).
    pub res_scale: f32,
    /// Highest internal resolution scale dynamic tuning may rise to when there is
    /// headroom. Never below native, even if the initial scale is.
    pub res_scale_ceiling: f32,
    /// Whether automatic Native 4K scaling is recommended for this GPU.
    pub target_4k: bool,
    /// Recommended ASTC texture recompression setting.
    pub enable_texture_recompression: bool,
    /// Recommended async/GPL pipeline compilation setting.
    pub enable_async_shader_compile: bool,
    /// Short human-readable tier summary (e.g. `"Low-VRAM / iGPU"`, `"Mid-Range"`, `"High-VRAM 4K"`).
    pub tier_label: &'static str,
}

/// Computes optimal graphics settings from detected GPU name, VRAM budget,
/// GPL support, CPU core count, and desired target FPS (`30`..=`240`).
#[must_use]
pub fn recommend_hardware_auto_tune(
    gpu_name: &str,
    vram_budget_mib: u64,
    gpl_supported: bool,
    cpu_threads: usize,
    target_fps: u32,
) -> HardwareAutoTuneRecommendation {
    let lower = gpu_name.to_ascii_lowercase();
    let is_integrated = lower.contains("iris")
        || lower.contains("uhd")
        || lower.contains("hd graphics")
        || lower.contains("radeon(tm) graphics")
        || lower.contains("radeon graphics")
        || lower.contains("780m")
        || lower.contains("680m")
        || lower.contains("arc(tm) graphics")
        || lower.contains("llvmpipe")
        || lower.contains("swiftshader");

    let (tier_label, vram_usage_mode, res_scale, target_4k, recomp) =
        if is_integrated || vram_budget_mib == 0 || vram_budget_mib <= 4_608 {
            let base_scale = if target_fps >= 120 { 0.75 } else { 1.0 };
            (
                if is_integrated {
                    "Integrated GPU"
                } else {
                    "4 GiB Low-VRAM GPU"
                },
                VramUsageMode::Conservative,
                base_scale,
                false,
                true,
            )
        } else if vram_budget_mib <= 9_216 {
            let base_scale = if target_fps >= 120 { 1.0 } else { 1.5 };
            (
                "Mid-Range 6-8 GiB GPU",
                VramUsageMode::Balanced,
                base_scale,
                false,
                true,
            )
        } else if vram_budget_mib < 15_360 {
            (
                "High-VRAM 10-12 GiB 4K GPU",
                VramUsageMode::Aggressive,
                2.0,
                true,
                false,
            )
        } else {
            (
                "Enthusiast 16+ GiB 4K GPU",
                VramUsageMode::HighEnd,
                2.0,
                true,
                false,
            )
        };

    HardwareAutoTuneRecommendation {
        gpu_name: if gpu_name.is_empty() {
            "Unknown GPU".to_owned()
        } else {
            gpu_name.to_owned()
        },
        vram_budget_mib,
        gpl_supported,
        cpu_threads: cpu_threads.max(1),
        vram_usage_mode,
        res_scale,
        res_scale_ceiling: res_scale.max(1.0),
        target_4k,
        enable_texture_recompression: recomp,
        enable_async_shader_compile: gpl_supported,
        tier_label,
    }
}

/// Applies hardware auto-tuned defaults onto `config` when enabled.
///
/// Respects explicit `target_4k` while adapting VRAM eviction, ASTC
/// recompression, async GPL compilation, and the resolution scale ceiling.
/// `config.res_scale` is what dynamic tuning may rise to, so it can be higher than
/// the recommended scale to start at.
pub fn apply_hardware_auto_tune(
    config: &mut GraphicsConfig,
    gpu_name: &str,
    vram_budget_mib: u64,
    gpl_supported: bool,
) -> HardwareAutoTuneRecommendation {
    let cpu_threads = std::thread::available_parallelism().map_or(4, std::num::NonZeroUsize::get);
    let rec = recommend_hardware_auto_tune(
        gpu_name,
        vram_budget_mib,
        gpl_supported,
        cpu_threads,
        config.auto_target_fps,
    );
    config.vram_usage_mode = rec.vram_usage_mode;
    config.enable_texture_recompression = rec.enable_texture_recompression;
    config.enable_async_shader_compile &= rec.enable_async_shader_compile;
    if !config.target_4k && !rec.target_4k {
        config.res_scale = config.res_scale.min(rec.res_scale_ceiling);
    }
    rec
}

/// The scale a title starts at, given the auto-tuned `config` and the
/// recommendation applied to it. `None` leaves it at `config.res_scale`.
fn initial_auto_tune_scale(
    config: &GraphicsConfig,
    rec: &HardwareAutoTuneRecommendation,
) -> Option<f32> {
    (!config.target_4k && !rec.target_4k).then(|| config.res_scale.min(rec.res_scale))
}

/// Probes the host Vulkan GPU & CPU to produce an immediate [`HardwareAutoTuneRecommendation`]
/// for the Settings UI one-click "Auto-Tune Now" action.
#[must_use]
pub fn probe_hardware_auto_tune(target_fps: u32) -> HardwareAutoTuneRecommendation {
    let cpu_threads = std::thread::available_parallelism().map_or(4, std::num::NonZeroUsize::get);
    VulkanRenderer::new().map_or_else(
        |_| recommend_hardware_auto_tune("Unknown GPU", 4_096, false, cpu_threads, target_fps),
        |renderer| {
            let hw = renderer.get_hardware_info();
            let (_, budget_mib) = renderer.vram_usage_mib();
            let gpl = renderer.graphics_pipeline_library_supported();
            recommend_hardware_auto_tune(&hw.gpu_model, budget_mib, gpl, cpu_threads, target_fps)
        },
    )
}

/// Drop the pipeline cache files of a title that have grown too large, if the shader codegen
/// changed since they were last looked through.
fn prune_pipeline_cache(shader_dir: &std::path::Path) {
    ryujinx_graphics_vulkan::prune_stale_pipeline_caches(
        &shader_dir.join("vulkan_pso.bin"),
        ryujinx_graphics_gpu::shader::disk_cache::CODEGEN_VERSION,
    );
}

/// Build the GPU stack over `view` using a pre-initialized [`VulkanRenderer`]
/// (falling back to [`NullRenderer`] if Vulkan creation failed).
#[must_use]
pub fn start_with_prepared_vulkan(
    renderer: Result<VulkanRenderer, ryujinx_graphics_vulkan::VulkanError>,
    view: GuestMemoryView,
    mut config: GraphicsConfig,
) -> (Arc<dyn GpuExecutorHandle>, Option<Arc<VulkanWindow>>) {
    match renderer {
        Ok(renderer) => {
            let gpl = renderer.graphics_pipeline_library_supported();
            let mut initial_scale = None;
            if config.auto_performance_tune {
                let hw = renderer.get_hardware_info();
                let (_, budget_mib) = renderer.vram_usage_mib();
                let rec = apply_hardware_auto_tune(&mut config, &hw.gpu_model, budget_mib, gpl);
                initial_scale = initial_auto_tune_scale(&config, &rec);
                eprintln!(
                    "[auto-tune] hardware profile: {} ({} MiB VRAM, GPL={}, {} CPU threads) -> tier={}, vram_mode={:?}, res_scale={:.2}x (up to {:.2}x), target_fps={}Hz",
                    rec.gpu_name,
                    rec.vram_budget_mib,
                    rec.gpl_supported,
                    rec.cpu_threads,
                    rec.tier_label,
                    config.vram_usage_mode,
                    initial_scale.unwrap_or(config.res_scale),
                    config.res_scale,
                    config.auto_target_fps,
                );
            }
            renderer.set_async_pipeline_compile(config.enable_async_shader_compile);
            renderer.set_skip_draw_while_compiling(config.skip_draw_while_compiling);
            if config.enable_shader_cache {
                if let (Some(cache_dir), Some(title_id)) = (&config.cache_dir, &config.title_id) {
                    let shader_dir = cache_dir
                        .join("games")
                        .join(title_id)
                        .join("cache")
                        .join("shader");
                    prune_pipeline_cache(&shader_dir);
                    renderer.set_pipeline_cache_path(shader_dir.join("vulkan_pso.bin"));
                }
            }
            let eds1 = renderer.extended_dynamic_state_supported();
            let eds2 = renderer.extended_dynamic_state2_supported();
            let vram_budget = renderer.memory_budget_supported();
            let backend_threading = !std::env::var("RYUJINX_BACKEND_THREADING")
                .is_ok_and(|v| v.eq_ignore_ascii_case("off") || v == "0");
            let win = renderer.window_arc();
            eprintln!(
                "[gpu] backend: Vulkan (GPL={gpl}, EDS1={eds1}, EDS2={eds2}, VRAM_budget={vram_budget}, threading={backend_threading}, async_pipelines={}, skip_draw={}, vram_mode={:?})",
                config.enable_async_shader_compile,
                config.skip_draw_while_compiling,
                config.vram_usage_mode,
            );
            let exec: Arc<dyn GpuExecutorHandle> = if backend_threading {
                let hooks = renderer.direct_threading_hooks();
                let res_hooks = renderer.direct_resource_hooks();
                let threaded = ThreadedRenderer::from_existing_with_direct(
                    renderer,
                    Some(hooks),
                    Some(res_hooks),
                );
                GpuExecutor::start_with_config_at_scale(threaded, view, config, initial_scale)
            } else {
                GpuExecutor::start_with_config_at_scale(renderer, view, config, initial_scale)
            };
            (exec, Some(win))
        }
        Err(err) => {
            eprintln!("[gpu] Vulkan unavailable ({err:?}); backend: NullRenderer");
            (
                GpuExecutor::start_with_config(NullRenderer, view, config),
                None,
            )
        }
    }
}

/// Build the GPU stack over `view` and start `GPU.MainThread` with the given
/// [`GraphicsConfig`].
///
/// Selects `backend` (`"vulkan"`, `"opengl"`, `"null"`, or `""` for auto) and
/// returns the executor handle plus the shared [`VulkanWindow`] handle when
/// running on Vulkan so a windowing host can attach a native OS surface.
#[must_use]
pub fn start_with_backend_and_config(
    backend: &str,
    view: GuestMemoryView,
    mut config: GraphicsConfig,
) -> (Arc<dyn GpuExecutorHandle>, Option<Arc<VulkanWindow>>) {
    if backend.eq_ignore_ascii_case("null") {
        eprintln!("[gpu] backend: NullRenderer");
        return (
            GpuExecutor::start_with_config(NullRenderer, view, config),
            None,
        );
    }
    if backend.eq_ignore_ascii_case("opengl") || backend.eq_ignore_ascii_case("gl") {
        config.enable_spirv_compilation_on_vulkan = false;
        match ThreadedRenderer::try_new(GlRenderer::new) {
            Ok(renderer) => {
                eprintln!("[gpu] backend: OpenGL");
                return (GpuExecutor::start_with_config(renderer, view, config), None);
            }
            Err(err) => {
                eprintln!("[gpu] OpenGL unavailable ({err:?}); falling back to Vulkan");
            }
        }
    }
    let prepared = VulkanRenderer::new_present_capable().or_else(|_| VulkanRenderer::new());
    start_with_prepared_vulkan(prepared, view, config)
}

/// Build the GPU stack over `view` and start `GPU.MainThread`.
///
/// Selects `backend` (`"vulkan"`, `"null"`, or `""` for auto) and returns the
/// executor handle plus the shared [`VulkanWindow`] handle when running on
/// Vulkan so a windowing host can attach a native OS surface.
#[must_use]
pub fn start_with_backend(
    backend: &str,
    view: GuestMemoryView,
) -> (Arc<dyn GpuExecutorHandle>, Option<Arc<VulkanWindow>>) {
    start_with_backend_and_config(backend, view, GraphicsConfig::default())
}

/// Build the GPU stack over the guest's memory `view` with the selected
/// backend and start the `GPU.MainThread` dispatch loop.
#[must_use]
pub fn start(view: GuestMemoryView) -> Arc<dyn GpuExecutorHandle> {
    let choice = std::env::var("RYUJINX_RENDERER").unwrap_or_default();
    start_with_backend(&choice, view).0
}

/// The [`ChannelProcessorContext`] of a channel, as the [`GPFifoDevice`] gets to see it.
struct ChannelFifo<R: Renderer + 'static>(Arc<ChannelProcessorContext<R>>);

impl<R: Renderer + 'static> FifoProcessor for ChannelFifo<R> {
    fn memory_manager(&self) -> &MemoryManager {
        self.0.memory_manager()
    }

    fn force_all_dirty(&self) {
        FifoProcessor::force_all_dirty(&*self.0);
    }

    fn process(&self, base_gpu_va: u64, command_buffer: &[i32]) {
        self.0.process(base_gpu_va, command_buffer);
    }

    fn process_yieldable(
        &self,
        base_gpu_va: u64,
        command_buffer: &[i32],
        force_first_sem: bool,
    ) -> Option<usize> {
        self.0
            .process_yieldable(base_gpu_va, command_buffer, force_first_sem)
    }

    fn with_session(&self, run: &mut dyn FnMut(&dyn FifoSession)) {
        self.0.with_session(run);
    }

    fn is_waiting_on_syncpoint(&self) -> bool {
        self.0.is_waiting_on_syncpoint()
    }

    /// Forgets the method that the channel was in the middle of, but none of the
    /// registers and macros that the guest set up.
    fn recover(&self) {
        let channel = self.0.channel();
        let mut processor = channel.processor_mut();
        let class = std::mem::replace(processor.fifo_class_mut(), GPFifoClass::new());
        *processor = GPFifoProcessor::new();
        *processor.fifo_class_mut() = class;
        drop(processor);
        channel.device().set_flush_skips(0);
    }
}

/// Direct per-channel GPFIFO submitter holding the pre-interned
/// [`GPFifoDevice`] `processor_id` and bound [`MemoryManager`] so hot-path
/// `SubmitGpfifoEx` submits with zero `RwLock`, `HashMap`, or `Arc::clone`
/// overhead per call.
///
/// The `processor_id` is valid for as long as this exists, so anything that is pushed to
/// the channel has to hold on to it meanwhile.
struct DirectChannelSubmitter {
    device: Arc<GPFifoDevice>,
    processor_id: u16,
    memory_manager: Arc<MemoryManager>,
}

impl Drop for DirectChannelSubmitter {
    fn drop(&mut self) {
        self.device.retire_processor(self.processor_id);
    }
}

impl std::fmt::Debug for DirectChannelSubmitter {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("DirectChannelSubmitter")
            .field("processor_id", &self.processor_id)
            .finish_non_exhaustive()
    }
}

impl GpuChannelSubmitter for DirectChannelSubmitter {
    #[inline]
    fn submit_gpfifo_batch(
        &self,
        wait_words: Option<&[u32]>,
        entries: &[u64],
        increment_words: Option<&[u32]>,
    ) {
        static GPU_TRACE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        if *GPU_TRACE.get_or_init(|| std::env::var_os("RYUJINX_GPU_TRACE").is_some()) {
            for &raw in entries {
                let va = (raw & 0xFFFF_FFFC) | (((raw >> 32) & 0xFF) << 32);
                let words = (raw >> 42) & 0x1F_FFFF;
                let mapped = self.memory_manager.is_mapped(va);
                eprintln!("[gpu-trace] entry va={va:#x} words={words} mapped={mapped}");
            }
        }
        self.device.submit_gpfifo_batch_by_id(
            self.processor_id,
            &self.memory_manager,
            wait_words,
            entries,
            increment_words,
        );
    }
}

/// Bound channel processor state cached on [`ChannelSlot`] after
/// `bind_channel`, including the direct [`DirectChannelSubmitter`] holding the
/// pre-interned [`GPFifoDevice`] `processor_id` and GPU [`MemoryManager`].
///
/// The order of the fields matters: the device lets go of the processor after the
/// submitter did, so that it is the GPU thread which drops the host resources.
#[derive(Clone)]
struct BoundChannel {
    processor: Arc<dyn FifoProcessor>,
    submitter: Arc<DirectChannelSubmitter>,
}

/// One GPU channel: created at `/dev/nvhost-gpu` open, its processor context
/// (the engine set) materializes when `BindChannel` attaches an address space
/// -- the C# split between `GpuContext.CreateChannel()` (constructor) and
/// `Channel.BindMemory` (as-gpu `BindChannel`).
struct ChannelSlot {
    channel: Arc<GpuChannel>,
    bound: Option<BoundChannel>,
}

/// Gives the buffer of a display frame back to the guest, which stops to render once it
/// has none left. Therefore also does so if the frame is lost to a panic.
struct FrameRelease {
    release: Arc<dyn Fn() + Send + Sync>,
    is_released: AtomicBool,
}

impl FrameRelease {
    fn new(release: Arc<dyn Fn() + Send + Sync>) -> Self {
        Self {
            release,
            is_released: AtomicBool::new(false),
        }
    }

    fn release(&self) {
        if !self.is_released.swap(true, Ordering::AcqRel) {
            (self.release)();
        }
    }
}

impl Drop for FrameRelease {
    fn drop(&mut self) {
        if std::thread::panicking() {
            self.release();
        }
    }
}

/// The live GPU executor (see module docs). Generic over the backend
/// renderer; [`start`] performs the runtime selection.
pub struct GpuExecutor<R: Renderer + 'static> {
    context: Arc<GpuContext<R>>,
    device: Arc<GPFifoDevice>,
    host1x: Host1xExecutor,
    channels: RwLock<HashMap<u64, ChannelSlot>>,
    address_spaces: RwLock<HashMap<u64, Arc<MemoryManager>>>,
    next_id: AtomicU64,
    presented_frames: Arc<AtomicU64>,
    frame_timestamps_us: Arc<Mutex<Vec<u64>>>,
    running: Arc<AtomicBool>,
    stop_lock: Mutex<()>,
    thread: Mutex<Option<std::thread::JoinHandle<()>>>,
}

impl<R: Renderer + 'static> std::fmt::Debug for GpuExecutor<R> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("GpuExecutor")
            .field("channels", &self.channels.read().len())
            .field("address_spaces", &self.address_spaces.read().len())
            .field(
                "presented_frames",
                &self.presented_frames.load(Ordering::Relaxed),
            )
            .finish_non_exhaustive()
    }
}

impl<R: Renderer + 'static> GpuExecutor<R> {
    /// Build the GPU stack over the guest's memory `view` with `renderer` and
    /// start the `GPU.MainThread` dispatch loop using default [`GraphicsConfig`].
    ///
    /// # Panics
    ///
    /// Panics if the GPU thread cannot be spawned.
    #[must_use]
    pub fn start_with(renderer: R, view: GuestMemoryView) -> Arc<Self> {
        Self::start_with_config(renderer, view, GraphicsConfig::default())
    }

    /// Build the GPU stack over the guest's memory `view` with `renderer` and
    /// `config`, and start the `GPU.MainThread` dispatch loop.
    ///
    /// # Panics
    ///
    /// Panics if the GPU thread cannot be spawned.
    #[must_use]
    pub fn start_with_config(
        renderer: R,
        view: GuestMemoryView,
        config: GraphicsConfig,
    ) -> Arc<Self> {
        Self::start_with_config_at_scale(renderer, view, config, None)
    }

    /// Like [`Self::start_with_config`], but render at `initial_scale` rather than
    /// at `config.res_scale` until dynamic tuning decides otherwise.
    #[allow(clippy::too_many_lines, clippy::cast_precision_loss)]
    fn start_with_config_at_scale(
        renderer: R,
        view: GuestMemoryView,
        config: GraphicsConfig,
        initial_scale: Option<f32>,
    ) -> Arc<Self> {
        let context = Arc::new(GpuContext::new(renderer, config, DirtyHacks::default()));
        if let Some(scale) = initial_scale {
            context.set_effective_res_scale(scale);
        }
        context.register_process(GUEST_PID, Box::new(GuestCpuMemory::new(view.clone())));
        let host1x = Host1xExecutor::new_with_physical_memory(
            view,
            context.physical_memory(GUEST_PID),
            context.synchronization_arc(),
        );

        let device = Arc::new(GPFifoDevice::new());
        let presented_frames = Arc::new(AtomicU64::new(0));
        let frame_timestamps_us = Arc::new(Mutex::new(Vec::new()));
        let running = Arc::new(AtomicBool::new(true));
        let (ready_tx, ready_rx) = std::sync::mpsc::sync_channel::<()>(1);

        let thread = {
            let context = Arc::clone(&context);
            let device = Arc::clone(&device);
            let presented_frames = Arc::clone(&presented_frames);
            let frame_timestamps_us = Arc::clone(&frame_timestamps_us);
            let running = Arc::clone(&running);
            std::thread::Builder::new()
                .name("GPU.MainThread".into())
                .spawn(move || {
                    // C# gpuLoop: claim the GPU thread (populates renderer
                    // capabilities), then wait-dispatch-present until stopped.
                    static GPU_TRACE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
                    let trace =
                        *GPU_TRACE.get_or_init(|| std::env::var_os("RYUJINX_GPU_TRACE").is_some());
                    let bench_start_us: Option<u64> = std::env::var("RYUJINX_BENCH_START_MS")
                        .ok()
                        .and_then(|s| s.parse::<u64>().ok())
                        .map(|ms| ms.saturating_mul(1000));
                    let bench_start_frame: Option<u64> = std::env::var("RYUJINX_BENCH_START_FRAME")
                        .ok()
                        .and_then(|s| s.parse::<u64>().ok());
                    context.set_gpu_thread();
                    let _ = ready_tx.send(());
                    let prof = ryujinx_common::performance_counter::perf_prof::enabled();
                    let gpu_stage = Arc::new(std::sync::atomic::AtomicU32::new(0));
                    let gpu_iter = Arc::new(std::sync::atomic::AtomicU64::new(0));
                    if prof {
                        let wd_running = Arc::clone(&running);
                        let wd_stage = Arc::clone(&gpu_stage);
                        let wd_iter = Arc::clone(&gpu_iter);
                        let wd_frames = Arc::clone(&presented_frames);
                        let _ = std::thread::Builder::new()
                            .name("gpu-prof-wd".to_owned())
                            .spawn(move || {
                                let mut last_it = 0u64;
                                let mut last_f = 0u64;
                                let mut stalled_s = 0u32;
                                while wd_running.load(Ordering::Acquire) {
                                    std::thread::sleep(std::time::Duration::from_secs(2));
                                    if !wd_running.load(Ordering::Acquire) {
                                        break;
                                    }
                                    let it = wd_iter.load(Ordering::Relaxed);
                                    let f = wd_frames.load(Ordering::Relaxed);
                                    if it == last_it || f == last_f {
                                        stalled_s += 2;
                                        if stalled_s >= 6 {
                                            eprintln!(
                                                "[prof-gpu-wd] stalled {stalled_s}s stage={} iter={it} frames={f}",
                                                wd_stage.load(Ordering::Relaxed)
                                            );
                                        }
                                    } else {
                                        stalled_s = 0;
                                    }
                                    last_it = it;
                                    last_f = f;
                                }
                            });
                    }
                    // Every channel with work left is waiting for something. What
                    // provides it may still sit in the renderer's command batch.
                    let on_blocked = || {
                        // GPU writes only reach guest memory after a host sync.
                        context.create_host_sync_if_needed(HostSyncFlags::NONE);
                        // Queued like any other command, so flush last.
                        context.renderer().update_counters();
                        context.renderer().flush_commands();
                    };
                    let gpu_start = std::time::Instant::now();
                    let mut local_timestamps_us: Vec<u64> = Vec::with_capacity(4096);
                    let mut win_start_snap: Option<(
                        u64,
                        ryujinx_common::performance_counter::perf_prof::PerfSnapshot,
                    )> = None;
                    let mut last_present_t = std::time::Instant::now();
                    let mut last_snap =
                        ryujinx_common::performance_counter::perf_prof::snapshot();
                    let mut last_jit_cnt =
                        ryujinx_common::performance_counter::PerformanceCounter::jit_compile_count();
                    let mut last_jit_ns =
                        ryujinx_common::performance_counter::PerformanceCounter::jit_compile_total_ns();
                    while running.load(Ordering::Acquire) {
                        if prof {
                            gpu_iter.fetch_add(1, Ordering::Relaxed);
                            gpu_stage.store(1, Ordering::Relaxed);
                        }
                        let t_wait = prof.then(std::time::Instant::now);
                        let got_cmds = device.wait_for_commands();
                        if let Some(t0) = t_wait {
                            ryujinx_common::performance_counter::perf_prof::record_gpu_wait_fifo(
                                u64::try_from(t0.elapsed().as_nanos()).unwrap_or(u64::MAX),
                            );
                        }
                        if got_cmds {
                            if prof {
                                gpu_stage.store(2, Ordering::Relaxed);
                            }
                            let t_disp = prof.then(std::time::Instant::now);
                            let progressed = device.dispatch_calls_with_blocked_hook(
                                &|| context.run_deferred_actions(),
                                &on_blocked,
                            );
                            if prof {
                                gpu_stage.store(3, Ordering::Relaxed);
                            }
                            // Polling a blocked channel issues no commands, other
                            // than those that `on_blocked` flushes by itself.
                            if progressed {
                                contain_panic("flush", || {
                                    if context.has_pending_readback_sync() {
                                        context.create_host_sync_if_needed(HostSyncFlags::NONE);
                                    }
                                    context.renderer().flush_commands();
                                });
                            }
                            if let Some(t0) = t_disp {
                                ryujinx_common::performance_counter::perf_prof::record_gpu_dispatch(
                                    u64::try_from(t0.elapsed().as_nanos()).unwrap_or(u64::MAX),
                                );
                            }
                            if trace {
                                let sync = context.synchronization_arc();
                                let values: Vec<u32> =
                                    (0..4).map(|id| sync.get_syncpoint_value(id)).collect();
                                eprintln!("[gpu-trace] dispatched; syncpoints[0..4]={values:?}");
                            }
                        } else {
                            if prof {
                                gpu_stage.store(5, Ordering::Relaxed);
                            }
                            // Clear any interrupt raised to wake for display present
                            // when no FIFO command buffers were queued.
                            device.clear_interrupt();
                            contain_panic("deferred action", || {
                                if context.run_deferred_actions() {
                                    context.renderer().flush_commands();
                                }
                            });
                        }

                        if prof {
                            gpu_stage.store(4, Ordering::Relaxed);
                        }
                        while context.window().consume_frame_available() {
                            let t_pres = prof.then(std::time::Instant::now);
                            let ok = contain_panic("present", || context.present(Box::new(|| {})))
                                .unwrap_or(false);
                            if let Some(t0) = t_pres {
                                ryujinx_common::performance_counter::perf_prof::record_gpu_present(
                                    u64::try_from(t0.elapsed().as_nanos()).unwrap_or(u64::MAX),
                                );
                            }
                            if ok {
                                let n = presented_frames.fetch_add(1, Ordering::AcqRel) + 1;
                                let now = std::time::Instant::now();
                                let elapsed_us = u64::try_from(
                                    now.saturating_duration_since(gpu_start).as_micros(),
                                )
                                .unwrap_or(u64::MAX);
                                local_timestamps_us.push(elapsed_us);
                                if prof {
                                    let win_ready = bench_start_frame.is_some_and(|sf| n >= sf)
                                        || bench_start_us.is_some_and(|start| elapsed_us >= start);
                                    if win_start_snap.is_none() && win_ready {
                                        win_start_snap = Some((
                                            n,
                                            ryujinx_common::performance_counter::perf_prof::snapshot(),
                                        ));
                                    }
                                    let dt_ms =
                                        now.duration_since(last_present_t).as_secs_f64() * 1000.0;
                                    let snap =
                                        ryujinx_common::performance_counter::perf_prof::snapshot();
                                    let jit_cnt = ryujinx_common::performance_counter::PerformanceCounter::jit_compile_count();
                                    let jit_ns = ryujinx_common::performance_counter::PerformanceCounter::jit_compile_total_ns();
                                    if n > 1 && dt_ms >= 50.0 {
                                        log_gpu_perf_spike(
                                            n,
                                            dt_ms,
                                            &snap,
                                            &last_snap,
                                            jit_cnt.saturating_sub(last_jit_cnt),
                                            jit_ns.saturating_sub(last_jit_ns),
                                        );
                                    }
                                    last_present_t = now;
                                    last_snap = snap;
                                    last_jit_cnt = jit_cnt;
                                    last_jit_ns = jit_ns;
                                }
                                if trace {
                                    eprintln!("[gpu-trace] presented frame #{n}");
                                }
                            }
                        }
                    }
                    *frame_timestamps_us.lock() = local_timestamps_us;
                    if prof {
                        let total_f = presented_frames.load(Ordering::Relaxed);
                        log_gpu_perf_summary(total_f);
                        if let Some((start_f, start_s)) = win_start_snap {
                            log_gpu_perf_window(total_f.saturating_sub(start_f), &start_s);
                        }
                        let (commits, sync_all, ib_ns, vb_ns, ssbo_ns, ubo_ns, sup_ns) =
                            ryujinx_graphics_gpu::memory::buffer_manager::cbuf_sub_prof();
                        let (u_fast, u_sync, u_miss, u_multi, u_gal_ns) =
                            ryujinx_graphics_gpu::memory::buffer_manager::cbuf_ubo_detail_prof();
                        let (rep_cnt, rep_ns) = crate::gpu_memory::guest_reprotect_prof();
                        eprintln!(
                            "[prof-cbuf-sub] commits={commits} sync_all={sync_all} ib={:.1}ms vb={:.1}ms ssbo={:.1}ms ubo={:.1}ms sup={:.1}ms | ubo_det[fast={u_fast} sync={u_sync} miss={u_miss} multi={u_multi} gal={:.1}ms] | guest_reprotect={rep_cnt}({:.1}ms)",
                            ib_ns as f64 / 1e6,
                            vb_ns as f64 / 1e6,
                            ssbo_ns as f64 / 1e6,
                            ubo_ns as f64 / 1e6,
                            sup_ns as f64 / 1e6,
                            u_gal_ns as f64 / 1e6,
                            rep_ns as f64 / 1e6,
                        );
                    }
                    if std::env::var_os("RYUJINX_DIAG_STATS").is_some() {
                        context.dump_diag_stats();
                        ryujinx_common::system_interop::dump_process_memory_diag();
                    }
                })
                .expect("spawn GPU.MainThread")
        };
        // Wait for `GPU.MainThread` to finish `set_gpu_thread()` (populating
        // renderer capabilities) before callers can bind channels against it.
        let _ = ready_rx.recv();

        Arc::new(Self {
            context,
            device,
            host1x,
            channels: RwLock::new(HashMap::new()),
            address_spaces: RwLock::new(HashMap::new()),
            next_id: AtomicU64::new(1),
            presented_frames,
            frame_timestamps_us,
            running,
            stop_lock: Mutex::new(()),
            thread: Mutex::new(Some(thread)),
        })
    }

    /// The syncpoint seam for `nvdrv`, backed by this executor's
    /// synchronization manager -- the same counters the dispatched pushbuffer
    /// methods increment.
    #[must_use]
    pub fn syncpoints(&self) -> Arc<dyn GpuSyncpoints> {
        Arc::new(GpuBackedSyncpoints::new(self.context.synchronization_arc()))
    }

    /// The GPU context (diagnostics/integration).
    #[must_use]
    pub const fn context(&self) -> &Arc<GpuContext<R>> {
        &self.context
    }

    /// Number of frames presented through the host GPU window so far.
    #[must_use]
    pub fn presented_frames(&self) -> u64 {
        self.presented_frames.load(Ordering::Acquire)
    }

    /// Stop the GPU thread and wait for it to exit, flushing any pending
    /// shader cache writes and disposing GPU process caches. Idempotent and
    /// serialized: a concurrent caller waits until the in-progress GPU thread
    /// join and disposal finish rather than returning early into process exit.
    pub fn stop(&self) {
        self.running.store(false, Ordering::Release);
        // Abort any in-progress disk shader cache load / startup pre-warm pass
        // before shutting down the renderer or waiting on `GPU.MainThread`.
        self.context.cancel_shader_cache();
        // Signal the host renderer to stop compiling PSOs and skip queued
        // draws/dispatches immediately so `GPU.MainThread` and `gal-render`
        // never stall exit on unpresented frames (e.g. Kirby compute bursts).
        self.context.renderer().begin_shutdown();
        // Interrupt aborts any remaining entries in `dispatch_calls` and wakes
        // `wait_for_commands` so `GPU.MainThread` exits promptly.
        self.device.interrupt();
        let _stop_guard = self.stop_lock.lock();
        let Some(thread) = self.thread.lock().take() else {
            return;
        };
        let _ = thread.join();
        self.host1x.stop();
        // Release channel processors held in GPFifoDevice queues + channel map so
        // every channel drops cleanly and flushes diagnostics / shader caches.
        self.device.clear_on_stop();
        self.channels.write().clear();
        self.address_spaces.write().clear();
        self.context.dispose();
    }

    fn mint_id(&self) -> u64 {
        self.next_id.fetch_add(1, Ordering::Relaxed)
    }
}

impl<R: Renderer + 'static> GpuExecutorHandle for GpuExecutor<R> {
    fn syncpoints(&self) -> Arc<dyn GpuSyncpoints> {
        Self::syncpoints(self)
    }

    fn presented_frames(&self) -> u64 {
        Self::presented_frames(self)
    }

    fn frame_timestamps_us(&self) -> Vec<u64> {
        self.frame_timestamps_us.lock().clone()
    }

    fn effective_res_scale(&self) -> f32 {
        self.context.effective_res_scale()
    }

    fn stop(&self) {
        Self::stop(self);
    }
}

impl<R: Renderer + 'static> Drop for GpuExecutor<R> {
    fn drop(&mut self) {
        self.stop();
    }
}

impl<R: Renderer + 'static> GpuChannelBackend for GpuExecutor<R> {
    fn create_channel(&self) -> u64 {
        let id = self.mint_id();
        let channel = Arc::new(GpuChannel::new(Arc::clone(&self.device)));
        self.channels.write().insert(
            id,
            ChannelSlot {
                channel,
                bound: None,
            },
        );
        id
    }

    fn destroy_channel(&self, channel: u64) {
        // Dropped once the table is not locked anymore. The channel itself lives on until
        // the GPU thread is through with what was pushed to it.
        let _slot = self.channels.write().remove(&channel);
    }

    fn create_address_space(&self) -> u64 {
        let id = self.mint_id();
        let manager = Arc::new(self.context.create_memory_manager(GUEST_PID, 0));
        self.address_spaces.write().insert(id, manager);
        id
    }

    fn destroy_address_space(&self, as_id: u64) {
        let _manager = self.address_spaces.write().remove(&as_id);
    }

    fn as_map(&self, as_id: u64, cpu_va: u64, gpu_va: u64, size: u64, kind: u8) {
        let Some(manager) = self.address_spaces.read().get(&as_id).cloned() else {
            eprintln!("[gpu-exec] as_map on unknown address space {as_id}");
            return;
        };
        manager.map(cpu_va, gpu_va, size, PteKind::from_raw(kind));
    }

    fn as_unmap(&self, as_id: u64, gpu_va: u64, size: u64) {
        let Some(manager) = self.address_spaces.read().get(&as_id).cloned() else {
            eprintln!("[gpu-exec] as_unmap on unknown address space {as_id}");
            return;
        };
        manager.unmap(gpu_va, size);
    }

    fn bind_channel(&self, channel: u64, as_id: u64) {
        let Some(manager) = self.address_spaces.read().get(&as_id).cloned() else {
            eprintln!("[gpu-exec] bind_channel to unknown address space {as_id}");
            return;
        };
        let Some(physical) = self.context.physical_memory(GUEST_PID) else {
            unreachable!("GUEST_PID is registered in start()");
        };
        // Builds the engine set over the bound memory (C# Channel.BindMemory;
        // the processor context is the GPFifoProcessor ownership half). The
        // channel Arc is cloned out so the context is constructed without
        // holding the table lock.
        let gpu_channel = self
            .channels
            .read()
            .get(&channel)
            .map(|s| Arc::clone(&s.channel));
        let Some(gpu_channel) = gpu_channel else {
            eprintln!("[gpu-exec] bind_channel on unknown channel {channel}");
            return;
        };
        let processor = ChannelProcessorContext::new(
            Arc::clone(&self.context),
            gpu_channel,
            Arc::clone(&manager),
            physical,
        );
        processor.initialize_state();
        let processor: Arc<dyn FifoProcessor> = Arc::new(ChannelFifo(processor));
        let processor_id = self.device.intern_processor(&processor);
        let submitter = Arc::new(DirectChannelSubmitter {
            device: Arc::clone(&self.device),
            processor_id,
            memory_manager: manager,
        });
        let mut bound = Some(BoundChannel {
            processor,
            submitter,
        });
        // What it was bound to before is dropped once the table is not locked anymore, or
        // all of this, if the channel was closed in the meantime.
        if let Some(slot) = self.channels.write().get_mut(&channel) {
            std::mem::swap(&mut slot.bound, &mut bound);
        }
    }

    fn channel_submitter(&self, channel: u64) -> Option<Arc<dyn GpuChannelSubmitter>> {
        self.channels
            .read()
            .get(&channel)
            .and_then(|s| s.bound.as_ref())
            .map(|b| Arc::clone(&b.submitter) as Arc<dyn GpuChannelSubmitter>)
    }

    fn push_entries(&self, channel: u64, entries: &[u64]) {
        static GPU_TRACE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let bound = self
            .channels
            .read()
            .get(&channel)
            .and_then(|s| s.bound.clone());
        let Some(bound) = bound else {
            eprintln!("[gpu-exec] push_entries on unbound channel {channel}; entries dropped");
            return;
        };
        if *GPU_TRACE.get_or_init(|| std::env::var_os("RYUJINX_GPU_TRACE").is_some()) {
            let mm = bound.processor.memory_manager();
            for &raw in entries {
                // GpEntry: word0 bits 2..32 = va low (4-byte units), word1
                // bits 0..8 = va high, bits 10..31 = word count (the
                // `GPFifoDevice::create_command_buffer` decode).
                let va = (raw & 0xFFFF_FFFC) | (((raw >> 32) & 0xFF) << 32);
                let words = (raw >> 42) & 0x1F_FFFF;
                let mapped = mm.is_mapped(va);
                eprintln!("[gpu-trace] entry va={va:#x} words={words} mapped={mapped}");
            }
        }
        self.device.push_entries(bound.processor, entries);
    }

    fn push_host_command_buffer(&self, channel: u64, words: &[u32]) {
        let bound = self
            .channels
            .read()
            .get(&channel)
            .and_then(|s| s.bound.clone());
        let Some(bound) = bound else {
            eprintln!("[gpu-exec] host command buffer on unbound channel {channel}; dropped");
            return;
        };
        self.device
            .push_host_command_buffer_u32(bound.processor, words);
    }

    fn signal_new_entries(&self) {
        self.device.signal_new_entries();
    }

    fn submit_gpfifo_batch(
        &self,
        channel: u64,
        wait_words: Option<&[u32]>,
        entries: &[u64],
        increment_words: Option<&[u32]>,
    ) {
        let submitter = self
            .channels
            .read()
            .get(&channel)
            .and_then(|s| s.bound.as_ref())
            .map(|b| Arc::clone(&b.submitter));
        let Some(submitter) = submitter else {
            eprintln!(
                "[gpu-exec] submit_gpfifo_batch on unbound channel {channel}; submission dropped"
            );
            return;
        };
        submitter.submit_gpfifo_batch(wait_words, entries, increment_words);
    }

    fn interrupt(&self) {
        self.device.interrupt();
    }

    fn enqueue_display_frame(
        &self,
        frame: DisplayFrameRequest,
        release: Arc<dyn Fn() + Send + Sync>,
    ) -> bool {
        let (format, bpp) = map_display_color_format(frame.color_format);
        let cfg_aspect = self.context.config().aspect_ratio;
        let (is_stretched, aspect_x, aspect_y) = match cfg_aspect {
            ryujinx_common::configuration::AspectRatio::Stretched => (true, 0.0, 0.0),
            ryujinx_common::configuration::AspectRatio::Fixed4x3 => (false, 4.0, 3.0),
            ryujinx_common::configuration::AspectRatio::Fixed16x10 => (false, 16.0, 10.0),
            ryujinx_common::configuration::AspectRatio::Fixed21x9 => (false, 21.0, 9.0),
            ryujinx_common::configuration::AspectRatio::Fixed32x9 => (false, 32.0, 9.0),
            ryujinx_common::configuration::AspectRatio::Fixed16x9 => {
                match (u16::try_from(frame.width), u16::try_from(frame.height)) {
                    (Ok(w), Ok(h)) if w > 0 && h > 0 => (false, f32::from(w), f32::from(h)),
                    _ => (false, 16.0, 9.0),
                }
            }
        };
        let crop = ImageCrop {
            left: frame.crop_left,
            right: frame.crop_right,
            top: frame.crop_top,
            bottom: frame.crop_bottom,
            flip_x: frame.flip_x,
            flip_y: frame.flip_y,
            is_stretched,
            aspect_ratio_x: aspect_x,
            aspect_ratio_y: aspect_y,
        };
        let release = FrameRelease::new(release);
        self.context.window().enqueue_frame_thread_safe(
            GUEST_PID,
            frame.cpu_address,
            frame.width,
            frame.height,
            frame.stride,
            frame.is_linear,
            frame.gob_blocks_in_y,
            format,
            bpp,
            crop,
            Box::new(|_| {}),
            Box::new(move |_| release.release()),
            Box::new(()),
        )
    }

    fn signal_frame_ready(&self) {
        self.context.window().signal_frame_ready();
    }

    fn map_host1x_buffer(&self, cpu_va: u64, size: u64) -> Option<u32> {
        self.host1x.map_buffer(cpu_va, size)
    }

    fn unmap_host1x_buffer(&self, dma_va: u32) {
        self.host1x.unmap_buffer(dma_va);
    }

    fn create_host1x_context(&self) -> i64 {
        self.host1x.create_context()
    }

    fn destroy_host1x_context(&self, context_id: i64) {
        self.host1x.destroy_context(context_id);
    }

    fn submit_host1x_commands(&self, words: &[i32]) {
        self.host1x.submit(words);
    }

    fn submit_host1x_commands_with_context(&self, words: &[i32], context_id: i64) {
        self.host1x.submit_with_context(words, context_id);
    }

    fn submit_host1x_guest_buffer(&self, cpu_va: u64, words_count: usize) {
        self.host1x.submit_guest_buffer(cpu_va, words_count);
    }

    fn submit_host1x_guest_buffer_with_context(
        &self,
        cpu_va: u64,
        words_count: usize,
        context_id: i64,
    ) {
        self.host1x
            .submit_guest_buffer_with_context(cpu_va, words_count, context_id);
    }

    fn write_tracked_memory(&self, cpu_va: u64, data: &[u8]) -> bool {
        if let Some(pm) = self.context.physical_memory(GUEST_PID) {
            pm.write(cpu_va, data);
            return true;
        }
        false
    }
}

/// Emit per-frame spike diagnostics when `RYUJINX_PERF_PROFILE=1` is set.
#[allow(clippy::cast_precision_loss)]
fn log_gpu_perf_spike(
    frame: u64,
    dt_ms: f64,
    snap: &ryujinx_common::performance_counter::perf_prof::PerfSnapshot,
    last: &ryujinx_common::performance_counter::perf_prof::PerfSnapshot,
    jit_cnt_delta: u64,
    jit_ns_delta: u64,
) {
    eprintln!(
        "[prof-spike] f#{frame} dt={dt_ms:.1}ms | gpu_disp={:.1}ms gpu_wait={:.1}ms gpu_pres={:.1}ms | shdr={}({:.1}ms) prog={:.1}ms pso={}({:.1}ms) | draw={}({:.1}ms) rbuf={:.1}ms desc={:.1}ms(a={}) sub={}({:.1}ms) fence={}({:.1}ms) | jit={}({:.1}ms) t1={}({:.1}ms)",
        (snap.gpu_dispatch_ns - last.gpu_dispatch_ns) as f64 / 1e6,
        (snap.gpu_wait_fifo_ns - last.gpu_wait_fifo_ns) as f64 / 1e6,
        (snap.gpu_present_ns - last.gpu_present_ns) as f64 / 1e6,
        snap.shader_translate_cnt - last.shader_translate_cnt,
        (snap.shader_translate_ns - last.shader_translate_ns) as f64 / 1e6,
        (snap.shader_create_prog_ns - last.shader_create_prog_ns) as f64 / 1e6,
        snap.vk_pso_compile_cnt - last.vk_pso_compile_cnt,
        (snap.vk_pso_compile_ns - last.vk_pso_compile_ns) as f64 / 1e6,
        snap.vk_draw_calls - last.vk_draw_calls,
        (snap.vk_draw_ns - last.vk_draw_ns) as f64 / 1e6,
        (snap.vk_resolve_buf_ns - last.vk_resolve_buf_ns) as f64 / 1e6,
        (snap.vk_bind_desc_ns - last.vk_bind_desc_ns) as f64 / 1e6,
        snap.vk_desc_allocs - last.vk_desc_allocs,
        snap.vk_submit_cnt - last.vk_submit_cnt,
        (snap.vk_submit_ns - last.vk_submit_ns) as f64 / 1e6,
        snap.vk_wait_fence_cnt - last.vk_wait_fence_cnt,
        (snap.vk_wait_fence_ns - last.vk_wait_fence_ns) as f64 / 1e6,
        jit_cnt_delta / 2,
        jit_ns_delta as f64 / 1e6,
        snap.tier1_cnt - last.tier1_cnt,
        (snap.tier1_ns - last.tier1_ns) as f64 / 1e6,
    );
    eprintln!(
        "[prof-spike-fe] f#{frame} | sub0={}({:.1}ms) macro={:.1}ms ubo={:.1}ms comp={:.1}ms 2d={:.1}ms dma={:.1}ms[2d={}({:.1}ms)] | groups={:.1}ms ctex={:.1}ms cbuf={:.1}ms | vk_bset={}({:.1}ms,gpu={}) rpe_mir={}",
        snap.gpu_sub0_cnt - last.gpu_sub0_cnt,
        (snap.gpu_sub0_ns - last.gpu_sub0_ns) as f64 / 1e6,
        (snap.gpu_macro_ns - last.gpu_macro_ns) as f64 / 1e6,
        (snap.gpu_ubo_ns - last.gpu_ubo_ns) as f64 / 1e6,
        (snap.gpu_sub1_ns - last.gpu_sub1_ns) as f64 / 1e6,
        (snap.gpu_sub3_ns - last.gpu_sub3_ns) as f64 / 1e6,
        (snap.gpu_sub4_ns - last.gpu_sub4_ns) as f64 / 1e6,
        snap.dma_2d_cnt - last.dma_2d_cnt,
        (snap.dma_2d_ns - last.dma_2d_ns) as f64 / 1e6,
        (snap.gpu_state_groups_ns - last.gpu_state_groups_ns) as f64 / 1e6,
        (snap.gpu_commit_tex_ns - last.gpu_commit_tex_ns) as f64 / 1e6,
        (snap.gpu_commit_buf_ns - last.gpu_commit_buf_ns) as f64 / 1e6,
        snap.vk_buf_set_cnt - last.vk_buf_set_cnt,
        (snap.vk_buf_set_ns - last.vk_buf_set_ns) as f64 / 1e6,
        snap.vk_buf_set_gpu_cnt - last.vk_buf_set_gpu_cnt,
        snap.vk_rpe_mirror - last.vk_rpe_mirror,
    );
    eprintln!(
        "[prof-spike-macro] f#{frame} | sub1={:.1}ms bda={:.1}ms ssbo={:.1}ms post={:.1}ms draw={:.1}ms invk={}({:.1}ms)",
        (snap.gpu_m_sub1_ns - last.gpu_m_sub1_ns) as f64 / 1e6,
        (snap.gpu_m_bda_ns - last.gpu_m_bda_ns) as f64 / 1e6,
        (snap.gpu_m_ssbo_ns - last.gpu_m_ssbo_ns) as f64 / 1e6,
        (snap.gpu_m_post_ns - last.gpu_m_post_ns) as f64 / 1e6,
        (snap.gpu_m_draw_ns - last.gpu_m_draw_ns) as f64 / 1e6,
        snap.gal_m_invk_cnt - last.gal_m_invk_cnt,
        (snap.gal_m_invk_ns - last.gal_m_invk_ns) as f64 / 1e6,
    );
}

/// Emit per-callsite `BatchStream::invoke_tagged` summary when non-zero.
#[allow(clippy::cast_precision_loss)]
fn log_gal_invk_breakdown(
    tag: &str,
    total_cnt: u64,
    total_ns: u64,
    site_cnt: &[u64; ryujinx_common::performance_counter::perf_prof::GAL_INVK_SITE_COUNT],
    site_ns: &[u64; ryujinx_common::performance_counter::perf_prof::GAL_INVK_SITE_COUNT],
) {
    if total_cnt == 0 {
        return;
    }
    let mut parts = Vec::new();
    for (i, &name) in ryujinx_common::performance_counter::perf_prof::GAL_INVK_SITE_NAMES
        .iter()
        .enumerate()
    {
        let cnt = site_cnt[i];
        if cnt > 0 {
            let ms = site_ns[i] as f64 / 1e6;
            parts.push(format!("{name}={cnt}({ms:.1}ms)"));
        }
    }
    eprintln!(
        "{tag} total={total_cnt}({:.1}ms) | {}",
        total_ns as f64 / 1e6,
        parts.join(" "),
    );
}

/// Emit end-of-run GPU/Vulkan profiler summary when `RYUJINX_PERF_PROFILE=1` is set.
#[allow(clippy::cast_precision_loss)]
fn log_gpu_perf_summary(presented: u64) {
    let frames = presented.max(1) as f64;
    let s = ryujinx_common::performance_counter::perf_prof::snapshot();
    eprintln!(
        "[prof-gpu-sum] frames={frames:.0} | gpu_disp={:.1}ms({:.2}/f) gpu_wait={:.1}ms({:.2}/f) gpu_pres={:.1}ms({:.2}/f) | shdr={}({:.1}ms) prog={:.1}ms pso={}({:.1}ms) | draws={}({:.1}/f, {:.1}ms, {:.2}/f) rbuf={:.1}ms desc={:.1}ms(alloc={}) sub={}({:.1}ms) fence={}({:.1}ms)",
        s.gpu_dispatch_ns as f64 / 1e6,
        s.gpu_dispatch_ns as f64 / 1e6 / frames,
        s.gpu_wait_fifo_ns as f64 / 1e6,
        s.gpu_wait_fifo_ns as f64 / 1e6 / frames,
        s.gpu_present_ns as f64 / 1e6,
        s.gpu_present_ns as f64 / 1e6 / frames,
        s.shader_translate_cnt,
        s.shader_translate_ns as f64 / 1e6,
        s.shader_create_prog_ns as f64 / 1e6,
        s.vk_pso_compile_cnt,
        s.vk_pso_compile_ns as f64 / 1e6,
        s.vk_draw_calls,
        s.vk_draw_calls as f64 / frames,
        s.vk_draw_ns as f64 / 1e6,
        s.vk_draw_ns as f64 / 1e6 / frames,
        s.vk_resolve_buf_ns as f64 / 1e6,
        s.vk_bind_desc_ns as f64 / 1e6,
        s.vk_desc_allocs,
        s.vk_submit_cnt,
        s.vk_submit_ns as f64 / 1e6,
        s.vk_wait_fence_cnt,
        s.vk_wait_fence_ns as f64 / 1e6,
    );
    eprintln!(
        "[prof-gpu-fe] sub0={}({:.1}ms) macro={:.1}ms ubo={:.1}ms comp={:.1}ms i2m={:.1}ms 2d={:.1}ms dma={:.1}ms [2d={}({:.1}ms) 1d={}({:.1}ms) clr={}({:.1}ms) gob={}({:.1}ms)] | groups={:.1}ms ctex={:.1}ms cbuf={:.1}ms | vk_bset={}({:.1}ms, gpu={})",
        s.gpu_sub0_cnt,
        s.gpu_sub0_ns as f64 / 1e6,
        s.gpu_macro_ns as f64 / 1e6,
        s.gpu_ubo_ns as f64 / 1e6,
        s.gpu_sub1_ns as f64 / 1e6,
        s.gpu_sub2_ns as f64 / 1e6,
        s.gpu_sub3_ns as f64 / 1e6,
        s.gpu_sub4_ns as f64 / 1e6,
        s.dma_2d_cnt,
        s.dma_2d_ns as f64 / 1e6,
        s.dma_1d_copy_cnt,
        s.dma_1d_copy_ns as f64 / 1e6,
        s.dma_1d_clear_cnt,
        s.dma_1d_clear_ns as f64 / 1e6,
        s.dma_1d_gob_cnt,
        s.dma_1d_gob_ns as f64 / 1e6,
        s.gpu_state_groups_ns as f64 / 1e6,
        s.gpu_commit_tex_ns as f64 / 1e6,
        s.gpu_commit_buf_ns as f64 / 1e6,
        s.vk_buf_set_cnt,
        s.vk_buf_set_ns as f64 / 1e6,
        s.vk_buf_set_gpu_cnt,
    );
    eprintln!(
        "[prof-vk-gpu] gpu_busy={:.1}ms({:.2}/f) | rp_beg={}({:.1}/f) fclr={} rpe[rt={} buf={} cond={} comp={} bat={} mir={} qry={} tup={} bcp={} fls={} lay={} oth={}] | bar[all={} tex={} buf={}] clr[c={} ds={}] comp={} xfer={} | wait[ring={:.1} uab={:.1} sub={:.1} flsh={:.1} sync={:.1} buf={:.1} qry={:.1}]ms",
        s.vk_gpu_busy_ns as f64 / 1e6,
        s.vk_gpu_busy_ns as f64 / 1e6 / frames,
        s.vk_rp_begins,
        s.vk_rp_begins as f64 / frames,
        s.vk_rp_fast_clears,
        s.vk_rpe_rt,
        s.vk_rpe_buf,
        s.vk_rpe_cond,
        s.vk_rpe_comp,
        s.vk_rpe_batched,
        s.vk_rpe_mirror,
        s.vk_rpe_query,
        s.vk_rpe_tex_up,
        s.vk_rpe_buf_cp,
        s.vk_rpe_flush,
        s.vk_rpe_lay,
        s.vk_rpe_other,
        s.vk_barriers_all,
        s.vk_barriers_tex,
        s.vk_barriers_buf,
        s.vk_clears_color,
        s.vk_clears_ds,
        s.vk_computes,
        s.vk_img_transfers,
        s.vk_wait_ring_ns as f64 / 1e6,
        s.vk_wait_uab_ns as f64 / 1e6,
        s.vk_wait_sub_ns as f64 / 1e6,
        s.vk_wait_flush_ns as f64 / 1e6,
        s.vk_wait_sync_ns as f64 / 1e6,
        s.vk_wait_buf_ns as f64 / 1e6,
        s.vk_wait_qry_ns as f64 / 1e6,
    );
    log_gal_invk_breakdown(
        "[diag-invk]",
        s.gal_m_invk_cnt,
        s.gal_m_invk_ns,
        &s.gal_invk_site_cnt,
        &s.gal_invk_site_ns,
    );
}

/// Emit in-game-window-only GPU/Vulkan profiler deltas when both
/// `RYUJINX_PERF_PROFILE=1` and `RYUJINX_BENCH_START_MS` are configured.
#[allow(clippy::cast_precision_loss, clippy::similar_names)]
fn log_gpu_perf_window(
    window_frames: u64,
    start: &ryujinx_common::performance_counter::perf_prof::PerfSnapshot,
) {
    let frames = window_frames.max(1) as f64;
    let s = ryujinx_common::performance_counter::perf_prof::snapshot();
    let d_disp = s.gpu_dispatch_ns.saturating_sub(start.gpu_dispatch_ns);
    let d_wait = s.gpu_wait_fifo_ns.saturating_sub(start.gpu_wait_fifo_ns);
    let d_pres = s.gpu_present_ns.saturating_sub(start.gpu_present_ns);
    let d_shdr_c = s
        .shader_translate_cnt
        .saturating_sub(start.shader_translate_cnt);
    let d_shdr_ns = s
        .shader_translate_ns
        .saturating_sub(start.shader_translate_ns);
    let d_prog = s
        .shader_create_prog_ns
        .saturating_sub(start.shader_create_prog_ns);
    let d_pso_c = s
        .vk_pso_compile_cnt
        .saturating_sub(start.vk_pso_compile_cnt);
    let d_pso_ns = s.vk_pso_compile_ns.saturating_sub(start.vk_pso_compile_ns);
    let d_draws = s.vk_draw_calls.saturating_sub(start.vk_draw_calls);
    let d_draw_ns = s.vk_draw_ns.saturating_sub(start.vk_draw_ns);
    let d_rbuf = s.vk_resolve_buf_ns.saturating_sub(start.vk_resolve_buf_ns);
    let d_desc = s.vk_bind_desc_ns.saturating_sub(start.vk_bind_desc_ns);
    let d_alloc = s.vk_desc_allocs.saturating_sub(start.vk_desc_allocs);
    let d_sub_c = s.vk_submit_cnt.saturating_sub(start.vk_submit_cnt);
    let d_sub_ns = s.vk_submit_ns.saturating_sub(start.vk_submit_ns);
    let d_fence_c = s.vk_wait_fence_cnt.saturating_sub(start.vk_wait_fence_cnt);
    let d_fence_ns = s.vk_wait_fence_ns.saturating_sub(start.vk_wait_fence_ns);
    eprintln!(
        "[prof-gpu-win] frames={window_frames} | gpu_disp={:.1}ms({:.2}/f) gpu_wait={:.1}ms({:.2}/f) gpu_pres={:.1}ms({:.2}/f) | shdr={d_shdr_c}({:.1}ms) prog={:.1}ms pso={d_pso_c}({:.1}ms) | draws={d_draws}({:.1}/f, {:.1}ms, {:.2}/f) rbuf={:.1}ms desc={:.1}ms(alloc={d_alloc}) sub={d_sub_c}({:.1}ms) fence={d_fence_c}({:.1}ms)",
        d_disp as f64 / 1e6,
        d_disp as f64 / 1e6 / frames,
        d_wait as f64 / 1e6,
        d_wait as f64 / 1e6 / frames,
        d_pres as f64 / 1e6,
        d_pres as f64 / 1e6 / frames,
        d_shdr_ns as f64 / 1e6,
        d_prog as f64 / 1e6,
        d_pso_ns as f64 / 1e6,
        d_draws as f64 / frames,
        d_draw_ns as f64 / 1e6,
        d_draw_ns as f64 / 1e6 / frames,
        d_rbuf as f64 / 1e6,
        d_desc as f64 / 1e6,
        d_sub_ns as f64 / 1e6,
        d_fence_ns as f64 / 1e6,
    );
    eprintln!(
        "[prof-gpu-fe-win] sub0={}({:.1}ms) macro={:.1}ms ubo={:.1}ms comp={:.1}ms i2m={:.1}ms 2d={:.1}ms dma={:.1}ms [2d={}({:.1}ms) 1d={}({:.1}ms) clr={}({:.1}ms)] | groups={:.1}ms ctex={:.1}ms cbuf={:.1}ms | vk_bset={}({:.1}ms, gpu={})",
        s.gpu_sub0_cnt.saturating_sub(start.gpu_sub0_cnt),
        s.gpu_sub0_ns.saturating_sub(start.gpu_sub0_ns) as f64 / 1e6,
        s.gpu_macro_ns.saturating_sub(start.gpu_macro_ns) as f64 / 1e6,
        s.gpu_ubo_ns.saturating_sub(start.gpu_ubo_ns) as f64 / 1e6,
        s.gpu_sub1_ns.saturating_sub(start.gpu_sub1_ns) as f64 / 1e6,
        s.gpu_sub2_ns.saturating_sub(start.gpu_sub2_ns) as f64 / 1e6,
        s.gpu_sub3_ns.saturating_sub(start.gpu_sub3_ns) as f64 / 1e6,
        s.gpu_sub4_ns.saturating_sub(start.gpu_sub4_ns) as f64 / 1e6,
        s.dma_2d_cnt.saturating_sub(start.dma_2d_cnt),
        s.dma_2d_ns.saturating_sub(start.dma_2d_ns) as f64 / 1e6,
        s.dma_1d_copy_cnt.saturating_sub(start.dma_1d_copy_cnt),
        s.dma_1d_copy_ns.saturating_sub(start.dma_1d_copy_ns) as f64 / 1e6,
        s.dma_1d_clear_cnt.saturating_sub(start.dma_1d_clear_cnt),
        s.dma_1d_clear_ns.saturating_sub(start.dma_1d_clear_ns) as f64 / 1e6,
        s.gpu_state_groups_ns
            .saturating_sub(start.gpu_state_groups_ns) as f64
            / 1e6,
        s.gpu_commit_tex_ns.saturating_sub(start.gpu_commit_tex_ns) as f64 / 1e6,
        s.gpu_commit_buf_ns.saturating_sub(start.gpu_commit_buf_ns) as f64 / 1e6,
        s.vk_buf_set_cnt.saturating_sub(start.vk_buf_set_cnt),
        s.vk_buf_set_ns.saturating_sub(start.vk_buf_set_ns) as f64 / 1e6,
        s.vk_buf_set_gpu_cnt
            .saturating_sub(start.vk_buf_set_gpu_cnt),
    );
    let d_gpu_busy = s.vk_gpu_busy_ns.saturating_sub(start.vk_gpu_busy_ns);
    let d_rp_b = s.vk_rp_begins.saturating_sub(start.vk_rp_begins);
    let d_rp_e = s.vk_rp_ends.saturating_sub(start.vk_rp_ends);
    let d_ba = s.vk_barriers_all.saturating_sub(start.vk_barriers_all);
    let d_bt = s.vk_barriers_tex.saturating_sub(start.vk_barriers_tex);
    let d_bb = s.vk_barriers_buf.saturating_sub(start.vk_barriers_buf);
    let d_cc = s.vk_clears_color.saturating_sub(start.vk_clears_color);
    let d_cds = s.vk_clears_ds.saturating_sub(start.vk_clears_ds);
    let d_comp = s.vk_computes.saturating_sub(start.vk_computes);
    let d_xfer = s.vk_img_transfers.saturating_sub(start.vk_img_transfers);
    let d_wr = s.vk_wait_ring_ns.saturating_sub(start.vk_wait_ring_ns);
    let d_wu = s.vk_wait_uab_ns.saturating_sub(start.vk_wait_uab_ns);
    let d_ws = s.vk_wait_sub_ns.saturating_sub(start.vk_wait_sub_ns);
    let d_wf = s.vk_wait_flush_ns.saturating_sub(start.vk_wait_flush_ns);
    let d_wy = s.vk_wait_sync_ns.saturating_sub(start.vk_wait_sync_ns);
    let d_wb = s.vk_wait_buf_ns.saturating_sub(start.vk_wait_buf_ns);
    let d_wq = s.vk_wait_qry_ns.saturating_sub(start.vk_wait_qry_ns);
    let d_rt = s.vk_rpe_rt.saturating_sub(start.vk_rpe_rt);
    let d_rb = s.vk_rpe_buf.saturating_sub(start.vk_rpe_buf);
    let d_rc = s.vk_rpe_cond.saturating_sub(start.vk_rpe_cond);
    let d_rp = s.vk_rpe_comp.saturating_sub(start.vk_rpe_comp);
    let d_ra = s.vk_rpe_batched.saturating_sub(start.vk_rpe_batched);
    let d_rm = s.vk_rpe_mirror.saturating_sub(start.vk_rpe_mirror);
    let d_rq = s.vk_rpe_query.saturating_sub(start.vk_rpe_query);
    let d_rtu = s.vk_rpe_tex_up.saturating_sub(start.vk_rpe_tex_up);
    let d_rbc = s.vk_rpe_buf_cp.saturating_sub(start.vk_rpe_buf_cp);
    let d_rfl = s.vk_rpe_flush.saturating_sub(start.vk_rpe_flush);
    let d_rlay = s.vk_rpe_lay.saturating_sub(start.vk_rpe_lay);
    let d_ro = s.vk_rpe_other.saturating_sub(start.vk_rpe_other);
    let d_fclr = s.vk_rp_fast_clears.saturating_sub(start.vk_rp_fast_clears);
    let _ = d_rp_e;
    eprintln!(
        "[prof-vk-gpu-win] gpu_busy={:.1}ms({:.2}/f) | rp_beg={d_rp_b}({:.1}/f) fclr={d_fclr} rpe[rt={d_rt} buf={d_rb} cond={d_rc} comp={d_rp} bat={d_ra} mir={d_rm} qry={d_rq} tup={d_rtu} bcp={d_rbc} fls={d_rfl} lay={d_rlay} oth={d_ro}] | bar[all={d_ba} tex={d_bt} buf={d_bb}] clr[c={d_cc} ds={d_cds}] comp={d_comp} xfer={d_xfer} | wait[ring={:.1} uab={:.1} sub={:.1} flsh={:.1} sync={:.1} buf={:.1} qry={:.1}]ms",
        d_gpu_busy as f64 / 1e6,
        d_gpu_busy as f64 / 1e6 / frames,
        d_rp_b as f64 / frames,
        d_wr as f64 / 1e6,
        d_wu as f64 / 1e6,
        d_ws as f64 / 1e6,
        d_wf as f64 / 1e6,
        d_wy as f64 / 1e6,
        d_wb as f64 / 1e6,
        d_wq as f64 / 1e6,
    );
    let d_invk_cnt = s.gal_m_invk_cnt.saturating_sub(start.gal_m_invk_cnt);
    let d_invk_ns = s.gal_m_invk_ns.saturating_sub(start.gal_m_invk_ns);
    let d_site_cnt =
        std::array::from_fn(|i| s.gal_invk_site_cnt[i].saturating_sub(start.gal_invk_site_cnt[i]));
    let d_site_ns =
        std::array::from_fn(|i| s.gal_invk_site_ns[i].saturating_sub(start.gal_invk_site_ns[i]));
    log_gal_invk_breakdown(
        "[diag-invk-win]",
        d_invk_cnt,
        d_invk_ns,
        &d_site_cnt,
        &d_site_ns,
    );
}

#[cfg(test)]
mod tests {
    use super::{FrameRelease, GpuChannelBackend, GpuExecutor, GpuExecutorHandle, contain_panic};
    use ryujinx_cpu::HostMappedAddressSpace;
    use ryujinx_graphics_gal::BackendRenderer;
    use ryujinx_horizon::services::gpu_backend::DisplayFrameRequest;
    use ryujinx_kernel::memory::KMemoryPermission;
    use std::sync::Arc;
    use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};

    /// Words of a command buffer that increments syncpoint 9.
    const INCREMENT: [u32; 4] = [0x2001_001C, 0, 0x2001_001D, (9 << 8) | 1];

    /// Waits for the GPU thread to get something `done`.
    fn wait_until(what: &str, mut done: impl FnMut() -> bool) {
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(10);
        while !done() {
            assert!(std::time::Instant::now() < deadline, "timeout: {what}");
            std::thread::yield_now();
        }
    }

    // The limits depend on the RAM of the host, so nothing here lies in between.
    const SMALL_SHARD_BYTES: u64 = 12 * 1024 * 1024;
    const BLOATED_SHARD_BYTES: u64 = 32 * 1024 * 1024 + 1;

    /// Prune the pipeline caches of a title that has `files` and a `version`. Returns the
    /// names of the files that are left besides the version, and the new version.
    fn prune_files(name: &str, files: &[(&str, u64)], version: &[u8]) -> (Vec<String>, Vec<u8>) {
        let name = format!("switchemu_pso_{name}_{}", std::process::id());
        let dir = std::env::temp_dir().join(name);
        std::fs::create_dir_all(&dir).expect("create test dir");
        for (file, bytes) in files {
            let file = std::fs::File::create(dir.join(file)).expect("create cache");
            file.set_len(*bytes).expect("sparse file");
        }
        std::fs::write(dir.join("vulkan_pso.ver"), version).expect("write version");

        super::prune_pipeline_cache(&dir);

        let mut left: Vec<String> = std::fs::read_dir(&dir)
            .expect("test dir")
            .map(|entry| entry.expect("entry").file_name().to_string_lossy().into())
            .filter(|name| name != "vulkan_pso.ver")
            .collect();
        left.sort_unstable();
        let version = std::fs::read(dir.join("vulkan_pso.ver")).expect("version was updated");
        let _ = std::fs::remove_dir_all(&dir);
        (left, version)
    }

    #[test]
    fn prune_pipeline_cache_keeps_small_files_after_a_codegen_change() {
        let codegen_version = ryujinx_graphics_gpu::shader::disk_cache::CODEGEN_VERSION;
        let old = 0u32.to_le_bytes();
        let (left, version) = prune_files("legacy", &[("vulkan_pso.bin", 3)], &old);
        assert_eq!(left, ["vulkan_pso.bin"]);
        assert_eq!(version.len(), 8);
        assert_eq!(version[..4], codegen_version.to_le_bytes());

        let shards = [
            ("vulkan_pso.00.bin", SMALL_SHARD_BYTES),
            ("vulkan_pso.base.bin", 3),
        ];
        let (left, _) = prune_files("small", &shards, &old);
        assert_eq!(left, ["vulkan_pso.00.bin", "vulkan_pso.base.bin"]);
    }

    #[test]
    fn prune_pipeline_cache_migrates_a_short_version_once() {
        let codegen_version = ryujinx_graphics_gpu::shader::disk_cache::CODEGEN_VERSION;
        let shards = [
            ("vulkan_pso.00.bin", SMALL_SHARD_BYTES),
            ("vulkan_pso.31.bin", BLOATED_SHARD_BYTES),
        ];
        let short = codegen_version.to_le_bytes();
        let (left, version) = prune_files("migration", &shards, &short);
        assert_eq!(left, ["vulkan_pso.00.bin"]);
        assert_eq!(version.len(), 8);

        // The next launch leaves everything alone.
        let (left, same) = prune_files("next_launch", &shards, &version);
        assert_eq!(left, ["vulkan_pso.00.bin", "vulkan_pso.31.bin"]);
        assert_eq!(same, version);
    }

    /// End-to-end fence loop: an ioctl-shaped submit (map guest memory into
    /// the GPU address space, push a host syncpoint-increment buffer, signal)
    /// must increment the shared syncpoint ON THE GPU THREAD -- the contract
    /// `SubmitGpfifo`'s deferred fences rely on.
    #[test]
    fn host_command_buffer_increments_syncpoint_on_gpu_thread() {
        let mut space = HostMappedAddressSpace::new(8);
        let base = space.guest_base();
        space
            .map_heap(base, 4, KMemoryPermission::READ_AND_WRITE)
            .expect("map heap");

        let gpu = GpuExecutor::start_with(super::NullRenderer, space.memory_view());
        let syncpoints = gpu.syncpoints();

        let channel = gpu.create_channel();
        let as_id = gpu.create_address_space();
        gpu.bind_channel(channel, as_id);

        let before = syncpoints.read(9).expect("syncpoint 9 readable");

        // GPFIFO class: SyncpointValue = 0, then two SyncpointAction(9,
        // increment) -- the exact shape of C# CreateIncrementCommandBuffer
        // minus the WFI.
        let incr = (9u32 << 8) | 1;
        gpu.push_host_command_buffer(
            channel,
            &[0x2001_001C, 0, 0x2001_001D, incr, 0x2001_001D, incr],
        );
        gpu.signal_new_entries();

        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
        loop {
            let value = syncpoints.read(9).expect("syncpoint 9 readable");
            if value == before + 2 {
                break;
            }
            assert!(
                std::time::Instant::now() < deadline,
                "syncpoint 9 stuck at {value}"
            );
            std::thread::yield_now();
        }

        gpu.stop();
    }

    /// A channel that waits for something the GPU wrote gets to see it: that takes
    /// a host sync, which no other channel is there to ask for.
    #[test]
    fn blocked_channel_has_pending_gpu_writes_synced() {
        /// Stands in for a buffer that the GPU wrote the semaphore to.
        struct PendingWrite {
            view: ryujinx_cpu::GuestMemoryView,
            address: u64,
            synced_while_blocked: Arc<AtomicBool>,
        }

        impl ryujinx_graphics_gpu::synchronization::SyncActionHandler for PendingWrite {
            fn sync_pre_action(&mut self, _syncpoint: bool) -> bool {
                false
            }
            fn sync_action(&mut self, syncpoint: bool) -> bool {
                self.view.write(self.address, &7u32.to_le_bytes());
                // Once past the semaphore, the channel syncs for its syncpoint.
                self.synced_while_blocked
                    .store(!syncpoint, Ordering::SeqCst);
                true
            }
        }

        const SEMAPHORE_VA: u32 = 0x10_0000;

        let mut space = HostMappedAddressSpace::new(8);
        let base = space.guest_base();
        space
            .map_heap(base, 4, KMemoryPermission::READ_AND_WRITE)
            .expect("map heap");

        let gpu = GpuExecutor::start_with(super::NullRenderer, space.memory_view());
        let syncpoints = gpu.syncpoints();
        let channel = gpu.create_channel();
        let as_id = gpu.create_address_space();
        gpu.as_map(as_id, base, u64::from(SEMAPHORE_VA), 0x1000, 0);
        gpu.bind_channel(channel, as_id);

        let synced_while_blocked = Arc::new(AtomicBool::new(false));
        let pending = PendingWrite {
            view: space.memory_view(),
            address: base,
            synced_while_blocked: Arc::clone(&synced_while_blocked),
        };
        gpu.context().register_sync_action(Box::new(pending), false);

        // Ampere acquire of the value 7, then an increment of syncpoint 9.
        let before = syncpoints.read(9).expect("syncpoint 9 readable");
        let acquire = [0x2005_0017, SEMAPHORE_VA, 0, 7, 0, 0];
        let increment = [0x2001_001C, 0, 0x2001_001D, (9 << 8) | 1];
        gpu.push_host_command_buffer(channel, &[&acquire[..], &increment[..]].concat());
        gpu.signal_new_entries();

        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
        while syncpoints.read(9) == Some(before) {
            assert!(
                std::time::Instant::now() < deadline,
                "the channel stayed blocked"
            );
            std::thread::yield_now();
        }
        assert!(
            synced_while_blocked.load(Ordering::SeqCst),
            "the channel was forced past the semaphore"
        );
        gpu.stop();
    }

    /// A submit on a channel that was never bound to an address space is
    /// rejected loudly instead of faulting (C# would NRE on the null memory
    /// manager; the guest always binds before submitting).
    #[test]
    fn unbound_channel_drops_work() {
        let mut space = HostMappedAddressSpace::new(8);
        let base = space.guest_base();
        space
            .map_heap(base, 1, KMemoryPermission::READ_AND_WRITE)
            .expect("map heap");

        let gpu = GpuExecutor::start_with(super::NullRenderer, space.memory_view());
        let channel = gpu.create_channel();
        gpu.push_entries(channel, &[0]);
        gpu.push_host_command_buffer(channel, &[0x2001_001C, 0]);
        gpu.signal_new_entries();
        gpu.stop();
    }

    /// Closing either end frees all of it, even if the GPU thread did not get to what
    /// was submitted yet.
    #[test]
    fn closed_channels_and_address_spaces_are_freed() {
        const CYCLES: u32 = 20;

        let mut space = HostMappedAddressSpace::new(8);
        let base = space.guest_base();
        space
            .map_heap(base, 4, KMemoryPermission::READ_AND_WRITE)
            .expect("map heap");

        let gpu = GpuExecutor::start_with(super::NullRenderer, space.memory_view());
        let syncpoints = gpu.syncpoints();
        let before = syncpoints.read(9).expect("syncpoint 9 readable");

        let mut memory = Vec::new();
        for cycle in 0..CYCLES {
            let channel = gpu.create_channel();
            let spaces = [gpu.create_address_space(), gpu.create_address_space()];
            for as_id in spaces {
                gpu.as_map(as_id, base, 0x10_0000, 0x1000, 0);
                memory.push(Arc::downgrade(&gpu.address_spaces.read()[&as_id]));
                gpu.bind_channel(channel, as_id);
                gpu.push_host_command_buffer(channel, &INCREMENT);
            }
            // The guest may close the channel while another thread submits to it.
            let submitter = gpu.channel_submitter(channel).expect("channel is bound");
            if cycle % 2 == 0 {
                gpu.destroy_channel(channel);
            }
            for as_id in spaces {
                gpu.destroy_address_space(as_id);
            }
            submitter.submit_gpfifo_batch(None, &[], Some(&INCREMENT));
            gpu.destroy_channel(channel);
            gpu.destroy_address_space(spaces[0]);
        }
        assert!(gpu.channels.read().is_empty());
        assert!(gpu.address_spaces.read().is_empty());

        wait_until("processors", || gpu.device.processor_count() == 0);
        wait_until("memory managers", || {
            memory.iter().all(|memory| memory.strong_count() == 0)
        });
        assert_eq!(syncpoints.read(9), Some(before + 3 * CYCLES));
        gpu.stop();
    }

    /// The rest of the arguments would otherwise be taken from the next command buffer.
    #[test]
    fn a_recovered_channel_forgets_an_unfinished_method() {
        let space = HostMappedAddressSpace::new(8);
        let gpu = GpuExecutor::start_with(super::NullRenderer, space.memory_view());
        let syncpoints = gpu.syncpoints();
        let before = syncpoints.read(9).expect("syncpoint 9 readable");
        let channel = gpu.create_channel();
        let as_id = gpu.create_address_space();
        gpu.bind_channel(channel, as_id);

        let bound = gpu.channels.read()[&channel].bound.clone();
        let processor = bound.expect("channel is bound").processor;
        let increment = INCREMENT.map(|word| i32::from_ne_bytes(word.to_ne_bytes()));
        // SyncpointValue = 5, then one of 4 arguments to a method of the compute class.
        processor.process(0, &[0x2001_001C, 5, 0x2004_2040, 0]);
        processor.process(0, &increment);
        assert_eq!(syncpoints.read(9), Some(before), "taken for the arguments");

        processor.process(0, &[0x2004_2040, 0]);
        processor.recover();
        let value = gpu.channels.read()[&channel]
            .channel
            .processor()
            .fifo_class()
            .read(0x1C * 4);
        assert_eq!(value, 5, "the registers are kept");
        processor.process(0, &increment);
        assert_eq!(syncpoints.read(9), Some(before + 1));
        gpu.stop();
    }

    #[test]
    fn gpu_thread_survives_a_panic() {
        /// Panics the first time, like it may happen with malformed commands.
        struct FaultySync {
            panicked: Arc<AtomicBool>,
        }

        impl ryujinx_graphics_gpu::synchronization::SyncActionHandler for FaultySync {
            fn sync_pre_action(&mut self, _syncpoint: bool) -> bool {
                false
            }
            fn sync_action(&mut self, _syncpoint: bool) -> bool {
                assert!(self.panicked.swap(true, Ordering::SeqCst), "faulty sync");
                true
            }
        }

        let space = HostMappedAddressSpace::new(8);
        let gpu = GpuExecutor::start_with(super::NullRenderer, space.memory_view());
        let syncpoints = gpu.syncpoints();
        let before = syncpoints.read(9).expect("syncpoint 9 readable");
        let channel = gpu.create_channel();
        let as_id = gpu.create_address_space();
        gpu.bind_channel(channel, as_id);

        let panicked = Arc::new(AtomicBool::new(false));
        let faulty = FaultySync {
            panicked: Arc::clone(&panicked),
        };
        gpu.context().register_sync_action(Box::new(faulty), false);
        gpu.push_host_command_buffer(channel, &INCREMENT);
        gpu.signal_new_entries();
        wait_until("panic", || panicked.load(Ordering::SeqCst));

        let lost = syncpoints.read(9).expect("syncpoint 9 readable");
        gpu.push_host_command_buffer(channel, &INCREMENT);
        gpu.signal_new_entries();
        wait_until("increment", || syncpoints.read(9) > Some(lost));
        assert!(syncpoints.read(9) > Some(before));
        gpu.stop();
    }

    #[test]
    fn a_frame_lost_to_a_panic_is_released() {
        let releases = Arc::new(AtomicU32::new(0));
        let frame = || {
            let releases = Arc::clone(&releases);
            FrameRelease::new(Arc::new(move || {
                releases.fetch_add(1, Ordering::SeqCst);
            }))
        };

        let lost = frame();
        contain_panic("lost frame", || {
            let _lost = lost;
            panic!("lost device");
        });
        assert_eq!(releases.load(Ordering::SeqCst), 1);

        let presented = frame();
        presented.release();
        contain_panic("presented frame", || {
            let _presented = presented;
            panic!("lost device");
        });
        assert_eq!(releases.load(Ordering::SeqCst), 2);

        // Nobody is there to make use of it at the end of the run.
        drop(frame());
        assert_eq!(releases.load(Ordering::SeqCst), 2);
    }

    /// End-to-end display presentation: enqueueing a `DisplayFrameRequest` and
    /// signalling frame-ready + interrupt wakes `GPU.MainThread`, presents the
    /// texture through the renderer window, increments `presented_frames`, and
    /// invokes the `BufferQueue` release callback.
    #[test]
    fn display_frame_presents_and_invokes_release_callback() {
        let mut space = HostMappedAddressSpace::new(16);
        let base = space.guest_base();
        space
            .map_heap(base, 8, KMemoryPermission::READ_AND_WRITE)
            .expect("map heap");

        // Write a non-zero 64x64 RGBA8 framebuffer into guest memory.
        let view = space.memory_view();
        let fb = vec![0xAAu8; 64 * 64 * 4];
        view.write(base, &fb);

        let gpu = GpuExecutor::start_with(super::NullRenderer, view);
        let released = Arc::new(AtomicBool::new(false));
        let released_flag = Arc::clone(&released);

        let frame = DisplayFrameRequest {
            cpu_address: base,
            width: 64,
            height: 64,
            stride: 64 * 4,
            is_linear: true,
            gob_blocks_in_y: 1,
            color_format: (0x1 << 32) | (0x053 << 16) | (0x21 << 8) | 32,
            crop_left: 0,
            crop_top: 0,
            crop_right: 64,
            crop_bottom: 64,
            flip_x: false,
            flip_y: false,
        };
        assert!(gpu.enqueue_display_frame(
            frame,
            Arc::new(move || released_flag.store(true, Ordering::Release)),
        ));
        gpu.signal_frame_ready();
        gpu.interrupt();

        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
        while !released.load(Ordering::Acquire) || gpu.presented_frames() == 0 {
            assert!(
                std::time::Instant::now() < deadline,
                "frame did not present/release in time (presented={}, released={})",
                gpu.presented_frames(),
                released.load(Ordering::Acquire),
            );
            std::thread::yield_now();
        }
        assert_eq!(gpu.presented_frames(), 1);
        gpu.stop();
    }

    /// End-to-end Vulkan display presentation: guest framebuffer in RAM ->
    /// `GpuExecutor` with real `VulkanRenderer::new_present_capable()` ->
    /// `GpuContext::present` -> `VulkanWindow` swapchain blit -> screenshot
    /// pixel readback verifies the exact guest color reached the swapchain.
    #[test]
    fn vulkan_display_frame_presents_and_captures_guest_pixels() {
        let Ok(renderer) = super::VulkanRenderer::new_present_capable() else {
            eprintln!("skipping: Vulkan unavailable");
            return;
        };
        if !renderer.device().swapchain_supported()
            || !renderer.device().headless_surface_supported()
        {
            eprintln!("skipping: headless Vulkan present unsupported");
            return;
        }

        let mut space = HostMappedAddressSpace::new(16);
        let base = space.guest_base();
        space
            .map_heap(base, 8, KMemoryPermission::READ_AND_WRITE)
            .expect("map heap");

        // Fill a 64x64 linear RGBA8 guest framebuffer with solid green [0, 255, 0, 255]
        // (green is channel 1 in both RGBA8 and BGRA8 swapchains).
        let view = space.memory_view();
        let mut fb = vec![0u8; 64 * 64 * 4];
        for px in fb.chunks_exact_mut(4) {
            px.copy_from_slice(&[0, 255, 0, 255]);
        }
        view.write(base, &fb);

        let gpu = GpuExecutor::start_with(renderer, view);
        gpu.context().renderer().window().request_screenshot();

        let released = Arc::new(AtomicBool::new(false));
        let released_flag = Arc::clone(&released);
        let frame = DisplayFrameRequest {
            cpu_address: base,
            width: 64,
            height: 64,
            stride: 64 * 4,
            is_linear: true,
            gob_blocks_in_y: 1,
            color_format: (0x1 << 32) | (0x053 << 16) | (0x21 << 8) | 32,
            crop_left: 0,
            crop_top: 0,
            crop_right: 64,
            crop_bottom: 64,
            flip_x: false,
            flip_y: false,
        };
        assert!(gpu.enqueue_display_frame(
            frame,
            Arc::new(move || released_flag.store(true, Ordering::Release)),
        ));
        gpu.signal_frame_ready();
        gpu.interrupt();

        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
        while !released.load(Ordering::Acquire) || gpu.presented_frames() == 0 {
            assert!(
                std::time::Instant::now() < deadline,
                "Vulkan frame did not present in time"
            );
            std::thread::yield_now();
        }
        let shot = gpu
            .context()
            .renderer()
            .window()
            .take_screenshot()
            .expect("Vulkan swapchain screenshot captured");
        assert_eq!((shot.width, shot.height), (64, 64));
        assert_eq!(
            &shot.data[0..4],
            &[0, 255, 0, 255],
            "presented swapchain pixel matches guest FB"
        );
        gpu.stop();
    }

    #[test]
    fn concurrent_stop_waits_for_gpu_teardown() {
        let space = HostMappedAddressSpace::new(4);
        let gpu = GpuExecutor::start_with(super::NullRenderer, space.memory_view());
        let g1 = Arc::clone(&gpu);
        let g2 = Arc::clone(&gpu);
        let t1 = std::thread::spawn(move || g1.stop());
        let t2 = std::thread::spawn(move || g2.stop());
        t1.join().expect("first stop thread");
        t2.join().expect("second stop thread");
        assert!(gpu.thread.lock().is_none());
        assert!(
            gpu.context().shader_cache_cancel().load(Ordering::Acquire),
            "GpuExecutor::stop must cancel in-progress shader cache loading"
        );
    }

    #[test]
    fn recommend_hardware_auto_tune_classifies_igpu_4gb_8gb_11gb_and_24gb_tiers() {
        let igpu =
            super::recommend_hardware_auto_tune("Intel(R) Iris(R) Xe Graphics", 3900, true, 16, 60);
        assert_eq!(igpu.vram_usage_mode, super::VramUsageMode::Conservative);
        assert!(igpu.enable_texture_recompression);
        assert!(!igpu.target_4k);
        assert!((igpu.res_scale - 1.0).abs() < 1e-4);

        let gtx1650_120 =
            super::recommend_hardware_auto_tune("NVIDIA GeForce GTX 1650", 3457, true, 6, 120);
        assert_eq!(
            gtx1650_120.vram_usage_mode,
            super::VramUsageMode::Conservative
        );
        assert!(gtx1650_120.enable_texture_recompression);
        assert!((gtx1650_120.res_scale - 0.75).abs() < 1e-4);

        let mid =
            super::recommend_hardware_auto_tune("NVIDIA GeForce RTX 4060", 7800, true, 12, 60);
        assert_eq!(mid.vram_usage_mode, super::VramUsageMode::Balanced);
        assert!((mid.res_scale - 1.5).abs() < 1e-4);

        let gtx1080ti =
            super::recommend_hardware_auto_tune("NVIDIA GeForce GTX 1080 Ti", 11000, true, 6, 120);
        assert_eq!(gtx1080ti.vram_usage_mode, super::VramUsageMode::Aggressive);
        assert!(gtx1080ti.target_4k);
        assert!(!gtx1080ti.enable_texture_recompression);

        let high =
            super::recommend_hardware_auto_tune("NVIDIA GeForce RTX 4090", 24000, true, 24, 120);
        assert_eq!(high.vram_usage_mode, super::VramUsageMode::HighEnd);
        assert!(high.target_4k);
    }

    #[test]
    fn auto_tuned_scale_recovers_to_native_at_120_hz() {
        for (gpu_name, vram_mib, integrated) in [
            ("Intel(R) Iris(R) Xe Graphics", 3900, true),
            ("NVIDIA GeForce GTX 1650", 3457, false),
        ] {
            let mut config = super::GraphicsConfig {
                auto_performance_tune: true,
                auto_target_fps: 120,
                ..super::GraphicsConfig::default()
            };
            let rec = super::apply_hardware_auto_tune(&mut config, gpu_name, vram_mib, true);
            let mut scale =
                super::initial_auto_tune_scale(&config, &rec).expect("not rendering at 4K");
            assert!((scale - 0.75).abs() < 1e-4, "{gpu_name} starts at {scale}");

            // The title turns out to be light enough for 120 FPS, with VRAM to spare.
            let mut controller = ryujinx_graphics_gpu::gpu_context::AutoPerfController::new();
            controller.set_integrated_gpu(integrated);
            for _ in 0..600 {
                if let Some(next) = controller.on_frame_sample(
                    1000.0 / 120.0,
                    config.auto_target_fps,
                    config.res_scale,
                    scale,
                    1000,
                    vram_mib,
                    0,
                    false,
                ) {
                    scale = next;
                }
            }
            assert!((scale - 1.0).abs() < 1e-4, "{gpu_name} settled at {scale}");
        }
    }

    #[test]
    fn auto_tune_does_not_exceed_the_configured_scale() {
        for (user_scale, initial) in [(0.5, 0.5), (0.75, 0.75), (0.9, 0.75), (2.0, 0.75)] {
            let mut config = super::GraphicsConfig {
                res_scale: user_scale,
                auto_target_fps: 120,
                ..super::GraphicsConfig::default()
            };
            let rec =
                super::apply_hardware_auto_tune(&mut config, "NVIDIA GeForce GTX 1650", 3457, true);
            assert!((config.res_scale - user_scale.min(1.0)).abs() < 1e-4);
            let start = super::initial_auto_tune_scale(&config, &rec).expect("not at 4K");
            assert!((start - initial).abs() < 1e-4, "{user_scale} -> {start}");
        }

        // 4K picks its own scale once the title's resolution is known.
        let mut config = super::GraphicsConfig {
            target_4k: true,
            ..super::GraphicsConfig::default()
        };
        let rec =
            super::apply_hardware_auto_tune(&mut config, "NVIDIA GeForce GTX 1650", 3457, true);
        assert!(super::initial_auto_tune_scale(&config, &rec).is_none());
    }

    #[test]
    fn handle_reports_the_scale_in_effect() {
        let space = HostMappedAddressSpace::new(8);
        let start = |initial_scale| {
            GpuExecutor::start_with_config_at_scale(
                super::NullRenderer,
                space.memory_view(),
                super::GraphicsConfig::default(),
                initial_scale,
            )
        };
        let gpu = start(None);
        assert!((gpu.effective_res_scale() - 1.0).abs() < 1e-4);
        gpu.stop();

        let gpu = start(Some(0.75));
        assert!((gpu.effective_res_scale() - 0.75).abs() < 1e-4);
        gpu.context.set_effective_res_scale(1.0);
        assert!((gpu.effective_res_scale() - 1.0).abs() < 1e-4);
        gpu.stop();
    }
}
