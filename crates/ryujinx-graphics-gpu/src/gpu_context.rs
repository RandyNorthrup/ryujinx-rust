// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! GPU emulation context.
//!
//! Corresponds to C# `Ryujinx.Graphics.Gpu.GpuContext`.
//!
//! This is the central hub of the GPU emulation subsystem. It holds the host
//! renderer, synchronization manager, FIFO device, presentation window, and
//! per-process physical memory registry.

use std::any::Any;
use std::collections::{HashMap, VecDeque};
use std::sync::atomic::{AtomicBool, AtomicI64, AtomicU32, AtomicU64, Ordering};
use std::sync::{Arc, OnceLock};
use std::thread::{self, ThreadId};

use parking_lot::{Mutex, RwLock};
use ryujinx_common::configuration::DirtyHacks;
use ryujinx_common::performance_counter::PerformanceCounter;
use ryujinx_graphics_gal::types::{Capabilities, ImageCrop};
use ryujinx_graphics_gal::{Pipeline as _, Renderer, Window as GalWindow};

use crate::graphics_config::GraphicsConfig;
use crate::image::TextureSearchFlags;
use crate::image::texture_cache::TextureCache;
use crate::memory::support_buffer_updater::SupportBufferUpdater;
use crate::memory::{Buffer, BufferCache, BufferMigration, CpuMemoryBackend, PhysicalMemory};
use crate::shader::ShaderCache;
use crate::synchronization::{HostSyncFlags, SyncActionHandler, SynchronizationManager};
use crate::window::Window as PresentationWindow;

/// Per-process GPU resource caches shared across every channel bound to the
/// same guest [`PhysicalMemory`] (mirrors C# `PhysicalMemory.BufferCache` /
/// `TextureCache` / `ShaderCache`).
pub struct ProcessGpuCaches<R: Renderer + 'static> {
    /// Shared buffer cache for this process.
    pub buffer_cache: Arc<Mutex<BufferCache>>,
    /// Shared texture cache for this process.
    pub texture_cache: Arc<Mutex<TextureCache<R>>>,
    /// Shared shader cache for this process.
    pub shader_cache: Arc<Mutex<ShaderCache<R>>>,
    /// Ensures `shader_cache.initialize(...)` runs at most once per process,
    /// outside `GpuContext::process_caches`'s map lock.
    shader_cache_init: OnceLock<()>,
}

impl<R: Renderer + 'static> ProcessGpuCaches<R> {
    /// Creates a new per-process GPU cache bundle with uninitialized disk shader cache.
    #[must_use]
    pub const fn new(
        buffer_cache: Arc<Mutex<BufferCache>>,
        texture_cache: Arc<Mutex<TextureCache<R>>>,
        shader_cache: Arc<Mutex<ShaderCache<R>>>,
    ) -> Self {
        Self {
            buffer_cache,
            texture_cache,
            shader_cache,
            shader_cache_init: OnceLock::new(),
        }
    }

    /// Initializes the shared [`ShaderCache`] at most once outside the
    /// `GpuContext::process_caches` map lock, honoring `cancel`.
    pub fn ensure_shader_cache_initialized(&self, cancel: Arc<AtomicBool>) {
        self.shader_cache_init.get_or_init(|| {
            if !cancel.load(Ordering::Acquire) {
                self.shader_cache.lock().initialize(cancel);
            }
        });
    }
}

// ---------------------------------------------------------------------------
// Constants
// ---------------------------------------------------------------------------

/// Numerator of the nanosecond-to-Maxwell-tick fraction (614400000 Hz).
const NS_TO_TICKS_NUMERATOR: u64 = 384;

/// Denominator of the nanosecond-to-Maxwell-tick fraction.
const NS_TO_TICKS_DENOMINATOR: u64 = 625;

/// Fixed-point Q64 multiplier `ceil(384 * 2^64 / 625)` for bit-exact
/// nanosecond-to-Maxwell-tick conversion without division.
///
/// Exact error term is `625 * MULT - 384 * 2^64 == 81`, which guarantees
/// `((ns as u128 * MULT as u128) >> 64) == (ns * 384) / 625` for every
/// `ns <= floor((2^64 - 1) / 81) == NS_TO_TICKS_FAST_MAX` (~7.22 years).
const NS_TO_TICKS_MULT_64: u64 = 0x9d49_5182_a993_0be1;

/// Largest nanosecond value for which `((ns as u128 * NS_TO_TICKS_MULT_64 as u128) >> 64)`
/// is mathematically proven bit-exact (`((1u128 << 64) - 1) / 81`, ~7.22 years).
const NS_TO_TICKS_FAST_MAX: u64 = 0x0329_161f_9add_3c0c;

/// Number of sealed sync points [`GpuContext::bda_write_epoch_at_sync`] remembers. The
/// host is never this far behind.
const BDA_EPOCH_RING_LEN: usize = 256;

/// Why shaders have to see earlier guest memory writes also when they read them through raw
/// addresses, rather than possibly finding older data in their caches.
///
/// Writes by engines, like constant buffer updates, are none by themselves: the guest has
/// to follow up with one of these. See [`GpuContext::note_guest_barrier`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GuestBarrier {
    /// The guest invalidated the shader data caches.
    CacheInvalidate,
    /// The guest waited for its GPU to be idle.
    WaitForIdle,
    /// The guest waited for, or signalled, a syncpoint or semaphore.
    Sync,
    /// Commands that the guest CPU submitted began.
    Submission,
    /// A compute shader ran.
    Compute,
    /// Another engine than that for draws wrote memory: the switch to it and back waits
    /// for the GPU to be idle.
    EngineSwitch,
}

impl GuestBarrier {
    const NAMES: [&str; 6] = [
        "invalidate",
        "wfi",
        "sync",
        "submission",
        "compute",
        "engine_switch",
    ];
}

/// Keeps track of when guest writes have to be visible to raw reads by draws.
struct GuestBarriers {
    /// Counts the [`GuestBarrier`]s. Starts at one, so that zero is older than all.
    generation: AtomicU64,
    /// Number of them since the last statistics, by cause.
    causes: [AtomicU64; GuestBarrier::NAMES.len()],
    /// Draws since the last statistics that had guest writes published because of a
    /// [`GuestBarrier`].
    barrier_publishes: AtomicU64,
    /// The same, but only because of a search for writes by the guest CPU.
    search_publishes: AtomicU64,
}

impl GuestBarriers {
    const fn new() -> Self {
        Self {
            generation: AtomicU64::new(1),
            causes: [const { AtomicU64::new(0) }; GuestBarrier::NAMES.len()],
            barrier_publishes: AtomicU64::new(0),
            search_publishes: AtomicU64::new(0),
        }
    }

    fn dump_diag(&self) {
        use std::fmt::Write as _;
        let mut line = String::new();
        for (name, count) in GuestBarrier::NAMES.iter().zip(&self.causes) {
            let _ = write!(line, "{name}={} ", count.swap(0, Ordering::Relaxed));
        }
        eprintln!(
            "[diag-guest-barrier] {line}published_draws: barrier={} cpu_search={}",
            self.barrier_publishes.swap(0, Ordering::Relaxed),
            self.search_publishes.swap(0, Ordering::Relaxed),
        );
    }
}

/// Discrete dynamic resolution ladder used by [`AutoPerfController`].
///
/// Sub-native steps stay on clean quarter multiples (`0.75x`, `0.50x`) so
/// deferred render targets and mip chains never create odd-eighth dimensions
/// or trigger multi-step RT reallocation churn on 4 GiB GPUs.
const AUTO_SCALE_STEPS: &[f32] = &[0.5, 0.75, 1.0, 1.25, 1.333_333_4, 1.5, 2.0, 2.4, 3.0];

/// Hysteresis-guarded runtime adaptive resolution scaler.
///
/// Tracks rolling presentation frame times and live Vulkan VRAM pressure
/// against the user's target refresh rate (`auto_target_fps`), stepping
/// internal resolution down cleanly under sustained GPU/VRAM load and
/// recovering smoothly when sustained headroom returns.
///
/// Includes frame-cap / CPU-bound detection: after stepping down due to frame
/// time, if the post-step EMA improves by `< 5%` (indicating a 30/60 Hz
/// internal game cap or CPU bottleneck rather than GPU fillrate), the previous
/// resolution scale is restored and frame-time step-downs back off for
/// `CAP_BACKOFF_FRAMES`. The lower scale stays if VRAM is short, since it still
/// saves memory.
#[derive(Debug)]
pub struct AutoPerfController {
    last_present: Option<std::time::Instant>,
    ema_frame_ms: f64,
    has_sample: bool,
    over_budget_streak: u32,
    under_budget_streak: u32,
    vram_pressure_streak: u32,
    extreme_slow_streak: u32,
    cooldown_frames: u32,
    cap_backoff_frames: u32,
    step_up_required_frames: u32,
    last_step_was_up: bool,
    /// `(prev_scale, pre_step_ema_ms, eval_frames_remaining)` to detect
    /// frame-capped / CPU-bound games where lowering scale did not improve FPS.
    pending_down_eval: Option<(f32, f64, u32)>,
    last_spill_bytes: u64,
    seeded_4k: bool,
    is_integrated_gpu: bool,
}

impl Default for AutoPerfController {
    fn default() -> Self {
        Self::new()
    }
}

impl AutoPerfController {
    /// Minimum consecutive frames above `1.12 * target_ms` before stepping down.
    const STEP_DOWN_FRAMES: u32 = 24;
    /// Minimum consecutive frames under VRAM pressure (discrete GPU above
    /// [`Self::vram_high_percent`], or growing spill) before stepping down.
    const VRAM_STEP_DOWN_FRAMES: u32 = 12;
    /// Largest VRAM budget treated as a small (4 GiB) card.
    const SMALL_VRAM_MAX_BUDGET_MIB: u64 = 4608;
    /// Base consecutive frames at/under target before stepping up (doubles on oscillation, capped at 720).
    const STEP_UP_BASE_FRAMES: u32 = 90;
    /// Maximum step-up hysteresis window after repeated oscillation.
    const STEP_UP_MAX_FRAMES: u32 = 720;
    /// Cooldown frames after a frame-time adjustment.
    const COOLDOWN_FRAMES: u32 = 45;
    /// Longer cooldown after a VRAM-triggered adjustment so old/new RTs finish retiring.
    const VRAM_COOLDOWN_FRAMES: u32 = 300;
    /// Evaluation window after a frame-time step-down to verify FPS actually improved.
    const CAP_EVAL_FRAMES: u32 = 36;
    /// Backoff duration after detecting a frame-capped or CPU-bound title (~30s at 60 Hz).
    const CAP_BACKOFF_FRAMES: u32 = 1_800;

    /// Creates a fresh controller state.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            last_present: None,
            ema_frame_ms: 16.67,
            has_sample: false,
            over_budget_streak: 0,
            under_budget_streak: 0,
            vram_pressure_streak: 0,
            extreme_slow_streak: 0,
            cooldown_frames: 0,
            cap_backoff_frames: 0,
            step_up_required_frames: Self::STEP_UP_BASE_FRAMES,
            last_step_was_up: false,
            pending_down_eval: None,
            last_spill_bytes: 0,
            seeded_4k: false,
            is_integrated_gpu: false,
        }
    }

    /// Marks whether the host renderer is an integrated GPU (shared system memory
    /// where OS-reported VRAM budget fluctuates with other applications).
    pub const fn set_integrated_gpu(&mut self, integrated: bool) {
        self.is_integrated_gpu = integrated;
    }

    /// Returns `true` once on the first valid 4K viewport so `target_4k` seeds
    /// the initial runtime scale before adaptive scaling takes over.
    pub const fn take_4k_seed(&mut self) -> bool {
        if self.seeded_4k {
            false
        } else {
            self.seeded_4k = true;
            true
        }
    }

    /// Share of the VRAM budget in percent from which usage counts as pressure. Small
    /// cards react earlier when above `0.75x` so giant render targets downscale before
    /// texture eviction, but stay at `88%` once at `<= 0.75x` so idle textures between
    /// `82%` and `88%` do not unnecessarily push resolution down to `0.5x`.
    fn vram_high_percent(budget_mib: u64, cur_scale: f32) -> u64 {
        if budget_mib <= Self::SMALL_VRAM_MAX_BUDGET_MIB && cur_scale > 0.75 + 0.01 {
            82
        } else {
            88
        }
    }

    /// Returns the next lower ladder step strictly below `cur_scale` (clamped at `0.5`).
    #[must_use]
    fn step_down(cur_scale: f32) -> Option<f32> {
        AUTO_SCALE_STEPS
            .iter()
            .copied()
            .rev()
            .find(|&s| s < cur_scale - 0.01)
    }

    /// Returns the next higher ladder step strictly above `cur_scale` and `<= ceiling`,
    /// or `ceiling` itself if it sits between two ladder steps.
    #[must_use]
    fn step_up(cur_scale: f32, ceiling: f32) -> Option<f32> {
        AUTO_SCALE_STEPS
            .iter()
            .copied()
            .find(|&s| s > cur_scale + 0.01 && s <= ceiling + 0.01)
            .or_else(|| (ceiling > cur_scale + 0.01).then_some(ceiling))
    }

    /// Records a presented frame timestamp and evaluates whether `res_scale` should adjust.
    #[allow(clippy::too_many_arguments)]
    pub fn on_present(
        &mut self,
        now: std::time::Instant,
        target_fps: u32,
        ceiling_scale: f32,
        cur_scale: f32,
        vram_used_mib: u64,
        vram_budget_mib: u64,
        vram_spill_bytes: u64,
        pso_compiling: bool,
    ) -> Option<f32> {
        let Some(prev) = self.last_present.replace(now) else {
            self.last_spill_bytes = vram_spill_bytes;
            return None;
        };
        let frame_ms = now.saturating_duration_since(prev).as_secs_f64() * 1000.0;
        self.on_frame_sample(
            frame_ms,
            target_fps,
            ceiling_scale,
            cur_scale,
            vram_used_mib,
            vram_budget_mib,
            vram_spill_bytes,
            pso_compiling,
        )
    }

    /// Deterministic frame-interval update (exposed for unit testing).
    #[allow(clippy::too_many_arguments)]
    pub fn on_frame_sample(
        &mut self,
        frame_ms: f64,
        target_fps: u32,
        ceiling_scale: f32,
        cur_scale: f32,
        vram_used_mib: u64,
        vram_budget_mib: u64,
        vram_spill_bytes: u64,
        pso_compiling: bool,
    ) -> Option<f32> {
        let spill_grew = vram_spill_bytes > self.last_spill_bytes;
        self.last_spill_bytes = vram_spill_bytes;

        if self.cap_backoff_frames > 0 {
            self.cap_backoff_frames -= 1;
        }
        if self.cooldown_frames > 0 {
            self.cooldown_frames -= 1;
            return None;
        }

        // Ignore one-time shader/PSO compile freezes or isolated scene-load gaps,
        // but accept sustained >250ms frames after 3 consecutive slow frames.
        if pso_compiling || !frame_ms.is_finite() || frame_ms <= 0.1 {
            self.extreme_slow_streak = 0;
            return None;
        }
        if frame_ms > 250.0 {
            self.extreme_slow_streak = self.extreme_slow_streak.saturating_add(1);
            if self.extreme_slow_streak < 3 {
                return None;
            }
        } else {
            self.extreme_slow_streak = 0;
        }

        let ceiling = if ceiling_scale.is_finite() && ceiling_scale >= 0.5 {
            ceiling_scale.min(4.0)
        } else {
            1.0
        };
        let target_ms = 1000.0 / f64::from(target_fps.clamp(15, 240));

        if self.has_sample {
            self.ema_frame_ms = frame_ms.mul_add(0.15, self.ema_frame_ms * 0.85);
        } else {
            self.ema_frame_ms = frame_ms;
            self.has_sample = true;
        }

        // On integrated GPUs (shared host RAM), OS-reported budget fluctuates with
        // background apps, so only react to actual VRAM spill growth.
        let vram_tight = !self.is_integrated_gpu
            && vram_budget_mib > 0
            && vram_used_mib.saturating_mul(100) >= vram_budget_mib * 80;
        let vram_ratio_high = !self.is_integrated_gpu
            && vram_budget_mib > 0
            && vram_used_mib.saturating_mul(100)
                >= vram_budget_mib * Self::vram_high_percent(vram_budget_mib, cur_scale);
        let vram_high = spill_grew || vram_ratio_high;
        let vram_safe_for_up = !spill_grew
            && (self.is_integrated_gpu
                || vram_budget_mib == 0
                || vram_used_mib.saturating_mul(100) <= vram_budget_mib * 75);

        // Verify whether a recent frame-time step-down actually improved frame times.
        if let Some((prev_scale, pre_ema, rem)) = self.pending_down_eval {
            if rem <= 1 {
                self.pending_down_eval = None;
                if self.ema_frame_ms >= pre_ema * 0.95 && prev_scale <= ceiling + 0.01 {
                    // Frame-capped or CPU-bound: lowering scale didn't help -> restore and back off.
                    self.cap_backoff_frames = Self::CAP_BACKOFF_FRAMES;
                    self.over_budget_streak = 0;
                    self.under_budget_streak = 0;
                    // The larger render targets would only add to VRAM pressure.
                    if !vram_high && !vram_tight {
                        self.cooldown_frames = Self::COOLDOWN_FRAMES;
                        self.has_sample = false;
                        return Some(prev_scale);
                    }
                }
            } else {
                self.pending_down_eval = Some((prev_scale, pre_ema, rem - 1));
            }
        }

        if vram_high {
            self.vram_pressure_streak = self.vram_pressure_streak.saturating_add(1);
            self.under_budget_streak = 0;
        } else {
            self.vram_pressure_streak = 0;
        }

        if self.cap_backoff_frames == 0
            && self.pending_down_eval.is_none()
            && self.ema_frame_ms > target_ms * 1.12
        {
            self.over_budget_streak = self.over_budget_streak.saturating_add(1);
            self.under_budget_streak = 0;
        } else if self.ema_frame_ms <= target_ms * 1.04 && vram_safe_for_up {
            self.under_budget_streak = self.under_budget_streak.saturating_add(1);
            self.over_budget_streak = 0;
        } else {
            self.over_budget_streak = 0;
            self.under_budget_streak = 0;
        }

        let vram_trigger = self.vram_pressure_streak >= Self::VRAM_STEP_DOWN_FRAMES;
        let frame_trigger = self.over_budget_streak >= Self::STEP_DOWN_FRAMES;
        if vram_trigger || frame_trigger {
            let pre_ema = self.ema_frame_ms;
            self.over_budget_streak = 0;
            self.under_budget_streak = 0;
            self.vram_pressure_streak = 0;
            if let Some(next) = Self::step_down(cur_scale) {
                if self.last_step_was_up {
                    self.step_up_required_frames = self
                        .step_up_required_frames
                        .saturating_mul(2)
                        .min(Self::STEP_UP_MAX_FRAMES);
                }
                self.last_step_was_up = false;
                self.has_sample = false;
                self.cooldown_frames = if vram_trigger || vram_tight {
                    Self::VRAM_COOLDOWN_FRAMES
                } else {
                    Self::COOLDOWN_FRAMES
                };
                self.pending_down_eval = if frame_trigger && !vram_trigger {
                    Some((cur_scale, pre_ema, Self::CAP_EVAL_FRAMES))
                } else {
                    None
                };
                return Some(next);
            }
        } else if self.under_budget_streak >= self.step_up_required_frames {
            self.over_budget_streak = 0;
            self.under_budget_streak = 0;
            if let Some(next) = Self::step_up(cur_scale, ceiling) {
                self.last_step_was_up = true;
                self.pending_down_eval = None;
                self.has_sample = false;
                self.cooldown_frames = Self::COOLDOWN_FRAMES;
                return Some(next);
            }
        }

        None
    }
}

// ---------------------------------------------------------------------------
// GpuContext
// ---------------------------------------------------------------------------

/// Sequence number of a [`GpuContext`], along with what made it advance.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SequencePoint {
    /// The sequence number. Resources are only checked for changes once for each.
    pub number: i32,
    /// How often it was advanced because something may have been written, as opposed to
    /// because of a new frame.
    pub writes: u32,
}

/// Boxed sync action queue storage.
type SyncActionList = Vec<Box<dyn SyncActionHandler + Send>>;

thread_local! {
    /// Recycled scratch vector for [`run_post_sync_actions`] so fired host
    /// syncs avoid per-sync `Vec` malloc/free churn while dropping every
    /// `Arc<Buffer>` before returning.
    static POST_SYNC_BUFFERS: std::cell::Cell<Vec<Arc<Buffer>>> =
        const { std::cell::Cell::new(Vec::new()) };
    /// Recycled scratch vector for surviving non-buffer sync actions so
    /// drained `Box<BufferSyncAction>` handles can be returned to their owning
    /// [`Buffer`] without dropping or reallocating them.
    static POST_SYNC_KEEP: std::cell::Cell<SyncActionList> =
        const { std::cell::Cell::new(Vec::new()) };
}

/// Runs post-sync actions across `local_actions` and `local_sp_actions`,
/// coalescing all [`Buffer`] post-actions into a single
/// [`Buffer::run_sync_actions_batched`] pass with one shared `ReprotectBatch`
/// and recycling each `Box<BufferSyncAction>` back onto its owning [`Buffer`].
fn run_post_sync_actions(
    local_actions: &mut SyncActionList,
    local_sp_actions: &mut SyncActionList,
    syncpoint: bool,
) {
    let diag = crate::engine::threed::semaphore_updater::sem_diag::enabled();
    let mut buffers = POST_SYNC_BUFFERS.take();
    buffers.clear();
    let mut keep = POST_SYNC_KEEP.take();
    keep.clear();
    let mut run_list = |list: &mut SyncActionList| {
        for mut action in list.drain(..) {
            if let Some(buf) = action.take_buffer_for_batch() {
                buf.recycle_sync_action(action);
                buffers.push(buf);
            } else {
                let t_other = diag.then(std::time::Instant::now);
                let remove = action.sync_action(syncpoint);
                if let Some(t) = t_other {
                    crate::memory::buffer::record_host_sync_post_tex_other(
                        u64::try_from(t.elapsed().as_nanos()).unwrap_or(u64::MAX),
                    );
                }
                if !remove {
                    keep.push(action);
                }
            }
        }
        if !keep.is_empty() {
            list.append(&mut keep);
        }
    };
    run_list(local_actions);
    run_list(local_sp_actions);
    if !buffers.is_empty() {
        Buffer::run_sync_actions_batched(&buffers);
        buffers.clear();
    }
    POST_SYNC_KEEP.set(keep);
    POST_SYNC_BUFFERS.set(buffers);
}

/// Re-inserts surviving sync actions ahead of concurrently registered ones, or
/// recycles an emptied `Vec`'s heap capacity into `slot.1` to avoid malloc/free
/// churn across fired host syncs.
fn finish_sync_action_list(
    slot: &Mutex<(SyncActionList, SyncActionList)>,
    flag: &AtomicBool,
    mut local: SyncActionList,
) {
    if local.is_empty() {
        if local.capacity() == 0 {
            return;
        }
        if let Some(mut guard) = slot
            .try_lock()
            .filter(|g| g.1.capacity() < local.capacity())
        {
            guard.1 = local;
        }
        return;
    }
    let mut guard = slot.lock();
    if !guard.0.is_empty() {
        local.append(&mut guard.0);
    }
    let old = std::mem::replace(&mut guard.0, local);
    if guard.1.capacity() < old.capacity() {
        guard.1 = old;
    }
    flag.store(true, Ordering::Release);
}

/// GPU emulation context.
///
/// Generic over the host renderer `R`, which provides buffer/texture/shader
/// creation and the presentation window.
pub struct GpuContext<R: Renderer> {
    // -- Host renderer --
    /// Host renderer backend. `Arc`-held so the one live backend instance can
    /// be shared with owners that need their own reference (the shader cache);
    /// with a real backend (one `VkDevice`) a second instance would be wrong.
    renderer: Arc<R>,

    // -- Synchronization --
    /// GPU synchronization manager (syncpoints).
    ///
    /// Held behind an [`Arc`] so the HLE layer can observe the *same* counters
    /// (C# shares the one `GpuContext.Synchronization` object reference with
    /// `Ryujinx.HLE`'s nvdrv services); see
    /// [`synchronization_arc`](Self::synchronization_arc).
    synchronization: Arc<SynchronizationManager>,
    /// Internal sequence number, which forces resource data updates, in the lower
    /// half. The upper one has [`SequencePoint::writes`].
    sequence: AtomicU64,
    /// Internal sync number -- denotes points where host sync can be requested.
    sync_number: AtomicU64,
    /// Actions to run when a CPU waiting syncpoint or barrier triggers, paired
    /// with a recycled spare `Vec` so `create_host_sync_if_needed` avoids
    /// malloc/free churn across tens of thousands of fired host syncs.
    sync_actions: Mutex<(SyncActionList, SyncActionList)>,
    /// Lock-free mirror indicating `sync_actions` may be non-empty.
    has_sync_actions: AtomicBool,
    /// Actions to run only when a syncpoint is incremented, paired with a
    /// recycled spare `Vec`.
    syncpoint_actions: Mutex<(SyncActionList, SyncActionList)>,
    /// Lock-free mirror indicating `syncpoint_actions` may be non-empty.
    has_syncpoint_actions: AtomicBool,
    /// Whether a sync is pending.
    pending_sync: AtomicBool,
    /// Lock-free mirror set when a buffer with prior guest readback history is
    /// modified by GPU work so engines can eagerly fire
    /// [`Self::create_host_sync_if_needed`] right after dispatch/copy completion.
    pending_readback_sync: AtomicBool,

    // -- Deferred actions --
    /// Queue of actions to run on the render thread.
    deferred_actions: Mutex<VecDeque<Box<dyn FnOnce() + Send>>>,

    // -- Physical memory registry --
    /// Per-process physical memory instances, keyed by PID.
    physical_memory_registry: RwLock<HashMap<u64, Arc<PhysicalMemory>>>,

    // -- Timing --
    /// First GPU timestamp (subtracted for guest-relative time).
    first_timestamp: u64,
    /// Cached effective `fast_gpu_time` setting (`RYUJINX_FAST_GPU_TIME` env
    /// override falling back to `config.fast_gpu_time`) to avoid `OnceLock`
    /// lookups on every `get_timestamp()` call.
    fast_gpu_time: bool,
    /// Monotonically increasing presented frame counter (incremented strictly
    /// once per [`present`](Self::present), unlike `sequence_number` which
    /// advances on every compute dispatch, semaphore, and DMA transfer).
    frame_number: AtomicU64,
    /// Monotonically increasing modification sequence.
    modified_sequence: AtomicI64,
    /// Graphics configuration.
    config: GraphicsConfig,
    /// Active runtime resolution scale (`f32::to_bits`), initialized from
    /// `config.res_scale` and dynamically refined when `config.target_4k` is enabled.
    effective_res_scale_bits: AtomicU32,

    // -- Thread tracking --
    /// Thread ID of the GPU thread. Set by [`set_gpu_thread`](Self::set_gpu_thread).
    gpu_thread: Mutex<Option<ThreadId>>,

    // -- Host capabilities (lazily set) --
    /// Host hardware capabilities, populated by [`set_gpu_thread`](Self::set_gpu_thread).
    capabilities: OnceLock<Capabilities>,

    // -- Dirty hacks --
    /// Enabled dirty hacks for the current title.
    dirty_hacks: DirtyHacks,

    // -- Buffer migrations --
    /// Pending buffer migrations waiting for sync completion.
    buffer_migrations: Mutex<Vec<Arc<BufferMigration>>>,
    /// Lock-free mirror indicating `buffer_migrations` may be non-empty.
    has_buffer_migrations: AtomicBool,
    /// Monotonic counter bumped whenever any host buffer replaces its backing
    /// handle in-place (e.g. `Buffer::change_backing`), forcing channel
    /// `BufferManager`s to rebind live handles.
    buffer_generation: AtomicU64,

    // -- Shared support buffer & per-process GPU caches --
    /// Support buffer UBO updater shared by all channels (C# `GpuContext.SupportBufferUpdater`).
    support_buffer_updater: Mutex<SupportBufferUpdater>,
    /// Per-`PhysicalMemory` shared [`TextureCache`], keyed by
    /// `Arc::as_ptr(&physical_memory) as usize`. Shared by both
    /// [`ChannelProcessorContext`](crate::engine::channel_context::ChannelProcessorContext)
    /// and [`present`](Self::present).
    texture_caches: Mutex<HashMap<usize, Arc<Mutex<TextureCache<R>>>>>,
    /// Per-`PhysicalMemory` shared GPU caches (`ProcessGpuCaches<R>`), keyed by
    /// `Arc::as_ptr(&physical_memory) as usize`.
    process_caches: Mutex<HashMap<usize, Arc<dyn Any + Send + Sync>>>,
    /// Shared cancellation token observed by disk shader cache loading and
    /// startup pre-warming so shutdown aborts them promptly.
    shader_cache_cancel: Arc<AtomicBool>,

    // -- Presentation window --
    /// Lock-free display presentation queue (C# `GpuContext.Window`).
    window: PresentationWindow,
    /// Whether an Ampere (`Switch 2` / `T239`) engine class has been bound on this context.
    is_ampere: AtomicBool,
    /// Monotonic counter incremented whenever GPU compute or BDA-write work is
    /// dispatched, allowing `MMEv2` DMA reads to synchronize with GPU memory ONCE
    /// per GPU-write batch instead of stalling on every read.
    gpu_write_epoch: AtomicU64,
    guest_barriers: GuestBarriers,
    /// Monotonic generation bumped ONLY on real guest-CPU visibility events
    /// (`Submission`, frame boundaries, or explicit pool-invalidation barriers)
    /// so descriptor pools skip re-scanning volatile pages on GPU-internal
    /// `advance_sequence()` ticks (`Sync`, `CacheInvalidate`, `Compute`,
    /// `EngineSwitch`, `WaitForIdle`). Sampler-only invalidations bump only
    /// this counter (observed by `SamplerPool`) while leaving
    /// `guest_tex_pool_barrier_gen` untouched.
    guest_pool_barrier_gen: AtomicU64,
    /// Texture-header-pool visibility generation bumped on full barriers
    /// (`Submission`, frame boundaries, `InvalidateTextureHeaderCacheNoWfi`),
    /// NOT on sampler-only invalidations (`InvalidateSamplerCacheNoWfi`), so
    /// 2 MiB TIC pools never run volatile sweeps on sampler-only barriers.
    guest_tex_pool_barrier_gen: AtomicU64,
    /// Monotonic generation bumped at every CPU->GPU memory visibility edge
    /// (`GuestBarrier::Submission`, CPU-signaled semaphore acquires, syncpoint
    /// waits, explicit CPU syncs, oversized guest-RAM 2D blits, and frame
    /// boundaries). Granular volatile-only UBO pages already synchronized at
    /// this generation skip redundant re-hashing across GPU-internal sequence
    /// advances (`Compute`, `EngineSwitch`, `WaitForIdle`, `CacheInvalidate`,
    /// GPU-only semaphores).
    guest_cpu_write_gen: AtomicU64,
    /// Monotonic command-buffer flush / frame epoch bumped on frame boundaries
    /// and strict host-sync submissions so streaming volatile UBOs distinguish
    /// idle first-touch pages in a new epoch from intra-epoch re-touches.
    gpu_flush_epoch: AtomicU64,
    /// Monotonic counter incremented ONLY when a shader using raw 64-bit BDA
    /// (`PhysicalStorageBuffer64`) runs, so `MMEv2` DMA reads outside
    /// `BufferCache` (e.g. NVN conditional-render report semaphores) never stall
    /// the GPU queue after ordinary SSBO-only compute dispatches.
    bda_write_epoch: AtomicU64,
    /// See [`Self::last_bda_write_sync`].
    last_bda_write_sync: AtomicU64,
    /// `(sync_number, bda_write_epoch)` of the most recently sealed sync points, each at
    /// `sync_number % BDA_EPOCH_RING_LEN`. `u64::MAX` is not a sync number.
    sealed_bda_epochs: Mutex<[(u64, u64); BDA_EPOCH_RING_LEN]>,
    /// Runtime hysteresis-guarded adaptive resolution controller (active when
    /// `config.auto_performance_tune` is enabled).
    auto_perf: Mutex<AutoPerfController>,
}

/// Configures the active guest DRAM size in GiB so host-side GPU caches
/// (such as the ASTC CPU decode cache) scale their RAM budgets to leave
/// headroom for Switch / Switch 2 guest memory.
pub fn set_guest_dram_gib(dram_gib: u64) {
    crate::image::host_data_cache::configure_guest_dram_gib(dram_gib);
}

impl<R: Renderer> GpuContext<R> {
    /// Configures the active guest DRAM size in GiB for host-side GPU cache
    /// budgeting (delegates to `set_guest_dram_gib`).
    pub fn set_guest_dram_gib(dram_gib: u64) {
        set_guest_dram_gib(dram_gib);
    }

    /// Creates a new GPU emulation context taking ownership of `renderer`.
    pub fn new(renderer: R, config: GraphicsConfig, dirty_hacks: DirtyHacks) -> Self {
        Self::from_shared_renderer(Arc::new(renderer), config, dirty_hacks)
    }

    /// Creates a new GPU emulation context backed by a shared `renderer`.
    ///
    /// Used by offline multi-title shader pre-compilation so a single headless
    /// Vulkan device/renderer can be reused cleanly across titles.
    pub fn from_shared_renderer(
        renderer: Arc<R>,
        config: GraphicsConfig,
        dirty_hacks: DirtyHacks,
    ) -> Self {
        if config
            .title_id
            .as_deref()
            .and_then(|tid| {
                let hex = tid.trim().trim_start_matches("0x").trim_start_matches("0X");
                u64::from_str_radix(hex, 16).ok()
            })
            .is_some_and(|tid| tid >= 0x0400_0000_0000_0000)
        {
            crate::image::host_data_cache::configure_guest_dram_gib(12);
        }
        let first_timestamp =
            convert_nanoseconds_to_ticks(PerformanceCounter::elapsed_nanoseconds());
        let fast_gpu_time = std::env::var("RYUJINX_FAST_GPU_TIME")
            .ok()
            .map_or(config.fast_gpu_time, |v| {
                v != "0" && !v.eq_ignore_ascii_case("false")
            });

        let mut auto_perf = AutoPerfController::new();
        let hw_model = renderer.get_hardware_info().gpu_model.to_ascii_lowercase();
        let is_igpu = hw_model.contains("iris")
            || hw_model.contains("uhd")
            || hw_model.contains("hd graphics")
            || hw_model.contains("radeon(tm) graphics")
            || hw_model.contains("radeon graphics")
            || hw_model.contains("780m")
            || hw_model.contains("680m")
            || hw_model.contains("arc(tm) graphics")
            || hw_model.contains("llvmpipe")
            || hw_model.contains("swiftshader");
        auto_perf.set_integrated_gpu(is_igpu);
        Self {
            renderer,
            synchronization: Arc::new(SynchronizationManager::new()),
            sequence: AtomicU64::new(0),
            sync_number: AtomicU64::new(0),
            sync_actions: Mutex::new((Vec::new(), Vec::new())),
            has_sync_actions: AtomicBool::new(false),
            syncpoint_actions: Mutex::new((Vec::new(), Vec::new())),
            has_syncpoint_actions: AtomicBool::new(false),
            pending_sync: AtomicBool::new(false),
            pending_readback_sync: AtomicBool::new(false),
            deferred_actions: Mutex::new(VecDeque::new()),
            physical_memory_registry: RwLock::new(HashMap::new()),
            first_timestamp,
            fast_gpu_time,
            frame_number: AtomicU64::new(0),
            modified_sequence: AtomicI64::new(0),
            effective_res_scale_bits: AtomicU32::new(config.res_scale.to_bits()),
            config,
            gpu_thread: Mutex::new(None),
            capabilities: OnceLock::new(),
            dirty_hacks,
            buffer_migrations: Mutex::new(Vec::new()),
            has_buffer_migrations: AtomicBool::new(false),
            buffer_generation: AtomicU64::new(0),
            support_buffer_updater: Mutex::new(SupportBufferUpdater::new()),
            texture_caches: Mutex::new(HashMap::new()),
            process_caches: Mutex::new(HashMap::new()),
            shader_cache_cancel: Arc::new(AtomicBool::new(false)),
            window: PresentationWindow::new(),
            is_ampere: AtomicBool::new(false),
            gpu_write_epoch: AtomicU64::new(0),
            guest_barriers: GuestBarriers::new(),
            guest_pool_barrier_gen: AtomicU64::new(1),
            guest_tex_pool_barrier_gen: AtomicU64::new(1),
            guest_cpu_write_gen: AtomicU64::new(1),
            gpu_flush_epoch: AtomicU64::new(1),
            bda_write_epoch: AtomicU64::new(0),
            last_bda_write_sync: AtomicU64::new(0),
            sealed_bda_epochs: Mutex::new([(u64::MAX, 0); BDA_EPOCH_RING_LEN]),
            auto_perf: Mutex::new(auto_perf),
        }
    }

    // -----------------------------------------------------------------------
    // Accessors
    // -----------------------------------------------------------------------

    /// Returns a reference to the GPU presentation window (C# `GpuContext.Window`).
    #[must_use]
    pub const fn window(&self) -> &PresentationWindow {
        &self.window
    }

    /// Returns the shared cancellation token observed by disk shader cache
    /// loading and startup pre-warming.
    #[must_use]
    pub fn shader_cache_cancel(&self) -> Arc<AtomicBool> {
        Arc::clone(&self.shader_cache_cancel)
    }

    /// Signals any in-progress disk shader cache load / startup pre-warm pass
    /// to abort immediately.
    pub fn cancel_shader_cache(&self) {
        self.shader_cache_cancel.store(true, Ordering::Release);
    }

    /// Marks whether this GPU context is running Switch 2 Ampere (`GA10B`/`T239`) classes.
    pub fn set_ampere_mode(&self, enabled: bool) {
        self.is_ampere.store(enabled, Ordering::Release);
        if enabled {
            crate::image::host_data_cache::configure_guest_dram_gib(12);
        }
    }

    /// Returns whether this GPU context is running Switch 2 Ampere (`GA10B`/`T239`) classes.
    #[must_use]
    pub fn is_ampere(&self) -> bool {
        self.is_ampere.load(Ordering::Acquire)
    }

    /// Returns the active runtime resolution scale multiplier.
    #[inline]
    #[must_use]
    pub fn effective_res_scale(&self) -> f32 {
        f32::from_bits(self.effective_res_scale_bits.load(Ordering::Acquire))
    }

    /// Updates the active runtime resolution scale multiplier (`0.5..=8.0`).
    pub fn set_effective_res_scale(&self, scale: f32) {
        let clamped = if scale.is_finite() && scale > 0.0 {
            scale.clamp(0.5, 8.0)
        } else {
            1.0
        };
        self.effective_res_scale_bits
            .store(clamped.to_bits(), Ordering::Release);
    }

    /// Computes the exact resolution-scale factor needed to bring a guest
    /// presentation viewport `(vis_w, vis_h)` inside a `(backing_w, backing_h)`
    /// surface to native 4K (`3840x2160`) without overscaling surfaces that are
    /// already 4K or exceeding 8K backing dimensions.
    #[must_use]
    pub fn compute_4k_target_scale(vis_w: i32, vis_h: i32, backing_w: i32, backing_h: i32) -> f32 {
        if vis_w <= 0 || vis_h <= 0 || vis_w >= 3840 || vis_h >= 2160 {
            return 1.0;
        }
        let ideal = match (vis_w, vis_h) {
            (2880, 1620) => 4.0 / 3.0,
            (2560, 1440) => 1.5,
            (1920, 1080) => 2.0,
            (1600, 900) => 2.4,
            (1280, 720) => 3.0,
            _ => (3840.0 / vis_w as f32)
                .min(2160.0 / vis_h as f32)
                .clamp(1.0, 4.0),
        };
        let bw = backing_w.max(vis_w) as f32;
        let bh = backing_h.max(vis_h) as f32;
        let max_by_backing = (8192.0 / bw).min(4608.0 / bh).max(1.0);
        ideal.min(max_by_backing).clamp(1.0, 4.0)
    }

    /// Increments the GPU-write epoch (called on compute dispatches and BDA/SSBO
    /// writes) so `MMEv2` DMA reads know when GPU memory may have changed.
    pub fn bump_gpu_write_epoch(&self) -> u64 {
        self.gpu_write_epoch.fetch_add(1, Ordering::AcqRel) + 1
    }

    /// Current GPU-write epoch.
    #[must_use]
    pub fn gpu_write_epoch(&self) -> u64 {
        self.gpu_write_epoch.load(Ordering::Acquire)
    }

    /// Notes that from now on, shaders have to see all earlier guest memory writes.
    #[inline]
    pub fn note_guest_barrier(&self, cause: GuestBarrier) {
        self.guest_barriers.causes[cause as usize].fetch_add(1, Ordering::Relaxed);
        self.guest_barriers
            .generation
            .fetch_add(1, Ordering::AcqRel);
        if cause == GuestBarrier::Submission {
            self.guest_pool_barrier_gen.fetch_add(1, Ordering::AcqRel);
            self.guest_tex_pool_barrier_gen
                .fetch_add(1, Ordering::AcqRel);
            self.guest_cpu_write_gen.fetch_add(1, Ordering::AcqRel);
        }
    }

    /// Current guest-CPU write visibility generation (bumped on submissions,
    /// CPU-signaled sync waits, explicit CPU syncs, and frame boundaries).
    #[inline]
    #[must_use]
    pub fn guest_cpu_write_gen(&self) -> u64 {
        self.guest_cpu_write_gen.load(Ordering::Acquire)
    }

    /// Advances the guest-CPU write visibility generation so volatile UBO
    /// pages re-check guest memory on their next draw bind.
    #[inline]
    pub fn bump_guest_cpu_write_gen(&self) {
        self.guest_cpu_write_gen.fetch_add(1, Ordering::AcqRel);
    }

    /// Current GPU command-buffer flush / frame epoch.
    #[inline]
    #[must_use]
    pub fn gpu_flush_epoch(&self) -> u64 {
        self.gpu_flush_epoch.load(Ordering::Acquire)
    }

    /// Advances [`Self::gpu_flush_epoch`] on frame boundaries and explicit
    /// command-buffer flushes / submissions.
    #[inline]
    pub fn advance_gpu_flush_epoch(&self) {
        self.gpu_flush_epoch.fetch_add(1, Ordering::AcqRel);
    }

    /// Current guest-CPU combined/sampler pool visibility generation.
    #[inline]
    #[must_use]
    pub fn guest_pool_barrier_gen(&self) -> u64 {
        self.guest_pool_barrier_gen.load(Ordering::Acquire)
    }

    /// Current guest-CPU texture-header pool visibility generation (excludes
    /// sampler-only `InvalidateSamplerCacheNoWfi` barriers).
    #[inline]
    #[must_use]
    pub fn guest_tex_pool_barrier_gen(&self) -> u64 {
        self.guest_tex_pool_barrier_gen.load(Ordering::Acquire)
    }

    /// Advance both sampler and texture-header pool visibility generations so
    /// descriptor pools re-check volatile pages on their next synchronization.
    #[inline]
    pub fn bump_guest_pool_barrier_gen(&self) {
        self.guest_pool_barrier_gen.fetch_add(1, Ordering::AcqRel);
        self.guest_tex_pool_barrier_gen
            .fetch_add(1, Ordering::AcqRel);
    }

    /// Advance ONLY the sampler-pool visibility generation (for
    /// `InvalidateSamplerCacheNoWfi`), avoiding full volatile TIC pool sweeps.
    #[inline]
    pub fn bump_guest_sampler_pool_barrier_gen(&self) {
        self.guest_pool_barrier_gen.fetch_add(1, Ordering::AcqRel);
    }

    /// Advance ONLY the texture-header-pool visibility generation (for
    /// `InvalidateTextureHeaderCacheNoWfi`), avoiding unnecessary volatile
    /// sampler-pool sweeps.
    #[inline]
    pub fn bump_guest_tex_pool_barrier_gen(&self) {
        self.guest_tex_pool_barrier_gen
            .fetch_add(1, Ordering::AcqRel);
    }

    /// Differs from an earlier value if there was a [`GuestBarrier`] since.
    #[inline]
    #[must_use]
    pub fn guest_barrier_generation(&self) -> u64 {
        self.guest_barriers.generation.load(Ordering::Acquire)
    }

    /// Makes uploaded guest writes visible to a draw reading via raw addresses.
    ///
    /// Called right before the draw after uploading everything it may read.
    /// `published` is the [`Self::guest_barrier_generation`] of the last call for the same
    /// channel. `has_searched` is whether writes by the guest CPU were looked for: they
    /// may be from before a barrier that an earlier draw accounted for already.
    pub fn publish_guest_writes(&self, published: &mut u64, has_searched: bool) {
        let generation = self.guest_barrier_generation();
        let publishes = if *published != generation {
            &self.guest_barriers.barrier_publishes
        } else if has_searched {
            &self.guest_barriers.search_publishes
        } else {
            return;
        };
        *published = generation;
        publishes.fetch_add(1, Ordering::Relaxed);
        self.renderer.pipeline().publish_buffer_writes();
    }

    /// Increments the global-BDA write epoch (and `gpu_write_epoch`) when a
    /// shader with raw `PhysicalStorageBuffer64` memory access executes.
    ///
    /// The [`sync_bda_page_table`](SupportBufferUpdater::sync_bda_page_table) for that
    /// shader has mapped every buffer it can reach by then, so no channel has to look at
    /// its buffers again because of this.
    pub fn bump_bda_write_epoch(&self) -> u64 {
        // Ahead of the epoch, whose reader must not take the write for a completed one.
        self.last_bda_write_sync
            .fetch_max(self.sync_number(), Ordering::AcqRel);
        self.gpu_write_epoch.fetch_add(1, Ordering::AcqRel);
        self.bda_write_epoch.fetch_add(1, Ordering::AcqRel) + 1
    }

    /// Current global-BDA write epoch.
    #[must_use]
    pub fn bda_write_epoch(&self) -> u64 {
        self.bda_write_epoch.load(Ordering::Acquire)
    }

    /// The [`Self::sync_number`] as of the last [`Self::bump_bda_write_epoch`]. Once that
    /// sync is completed, so are all writes through raw addresses.
    #[must_use]
    pub fn last_bda_write_sync(&self) -> u64 {
        self.last_bda_write_sync.load(Ordering::Acquire)
    }

    /// Records the current [`Self::bda_write_epoch`] as that of `sync_number`, which is
    /// about to be sealed: no later write is part of it.
    pub fn record_bda_epoch_at_sync(&self, sync_number: u64) {
        let slot = (sync_number % BDA_EPOCH_RING_LEN as u64) as usize;
        self.sealed_bda_epochs.lock()[slot] = (sync_number, self.bda_write_epoch());
    }

    /// The global-BDA write epoch when `sync_number` was sealed, or `None` if it was not
    /// yet, or too long ago.
    #[must_use]
    pub fn bda_write_epoch_at_sync(&self, sync_number: u64) -> Option<u64> {
        let slot = (sync_number % BDA_EPOCH_RING_LEN as u64) as usize;
        let (sealed, epoch) = self.sealed_bda_epochs.lock()[slot];
        (sealed == sync_number).then_some(epoch)
    }

    /// Returns a reference to the host renderer.
    pub fn renderer(&self) -> &R {
        &self.renderer
    }

    /// Print live GPU resource and synchronization diagnostics (`RYUJINX_DIAG_STATS=1`).
    pub fn dump_diag_stats(&self)
    where
        R: 'static,
    {
        self.renderer.dump_diag_stats();
        self.guest_barriers.dump_diag();
        crate::engine::channel_context::dump_mme_dma_diag();
        crate::image::texture::dump_tex_flush_diag();
        crate::memory::buffer::dump_ext_flush_diag();
        crate::memory::buffer::dump_host_sync_post_diag();
        crate::image::texture_bindings_manager::dump_ctex_diag();
        crate::image::sampler_pool::dump_sp_diag();
        crate::image::texture_pool::dump_tp_diag();
        let caches: Vec<Arc<ProcessGpuCaches<R>>> = {
            let map = self.process_caches.lock();
            map.values()
                .filter_map(|c| Arc::clone(c).downcast::<ProcessGpuCaches<R>>().ok())
                .collect()
        };
        for c in caches {
            c.texture_cache.lock().dump_diag_stats();
            c.buffer_cache.lock().dump_diag_stats();
        }
    }

    /// Returns a shared handle to the one live renderer instance (for owners
    /// that hold their own reference, e.g. the shader cache -- C# shares the
    /// single `IRenderer` object reference everywhere).
    pub fn renderer_arc(&self) -> Arc<R> {
        Arc::clone(&self.renderer)
    }

    /// Returns a reference to the synchronization manager.
    pub fn synchronization(&self) -> &SynchronizationManager {
        &self.synchronization
    }

    /// Returns a shared handle to the synchronization manager.
    ///
    /// Mirrors C# `GpuContext.Synchronization` being one object reference
    /// shared by everything that observes syncpoints: the HLE nvdrv services
    /// (`GpuBackedSyncpoints` in `ryujinx-hle`) clone this `Arc` so guest
    /// syncpoint reads/waits see exactly the counters the GPU engines advance.
    #[must_use]
    pub fn synchronization_arc(&self) -> Arc<SynchronizationManager> {
        Arc::clone(&self.synchronization)
    }

    /// Returns the current sequence number.
    pub fn sequence_number(&self) -> i32 {
        self.sequence_point().number
    }

    /// Returns the number of frames presented so far on this GPU context.
    #[inline]
    #[must_use]
    pub fn frame_number(&self) -> u64 {
        self.frame_number.load(Ordering::Relaxed)
    }

    /// Advances the presented frame counter by 1 (called once per present, and
    /// exposed for deterministic cache-eviction tests).
    pub fn advance_frame(&self) -> u64 {
        self.guest_pool_barrier_gen.fetch_add(1, Ordering::AcqRel);
        self.guest_tex_pool_barrier_gen
            .fetch_add(1, Ordering::AcqRel);
        self.guest_cpu_write_gen.fetch_add(1, Ordering::AcqRel);
        self.advance_gpu_flush_epoch();
        self.frame_number.fetch_add(1, Ordering::Relaxed) + 1
    }

    /// Returns the current sync number.
    pub fn sync_number(&self) -> u64 {
        self.sync_number.load(Ordering::Acquire)
    }

    /// Bumps the shared buffer-backing generation so all channel `BufferManager`s
    /// rebind host buffer handles after a backing replacement.
    pub fn bump_buffer_generation(&self) {
        self.buffer_generation.fetch_add(1, Ordering::AcqRel);
    }

    /// Current shared buffer-backing generation.
    #[must_use]
    pub fn buffer_generation(&self) -> u64 {
        self.buffer_generation.load(Ordering::Acquire)
    }

    /// Returns a reference to the graphics configuration.
    pub const fn config(&self) -> &GraphicsConfig {
        &self.config
    }

    /// Returns a reference to the dirty hacks.
    pub const fn dirty_hacks(&self) -> &DirtyHacks {
        &self.dirty_hacks
    }

    /// Returns a reference to the host hardware capabilities.
    ///
    /// # Panics
    ///
    /// Panics if [`set_gpu_thread`](Self::set_gpu_thread) has not been called.
    #[inline]
    pub fn capabilities(&self) -> &Capabilities {
        self.capabilities
            .get()
            .expect("capabilities not yet initialized -- call set_gpu_thread first")
    }

    // -----------------------------------------------------------------------
    // Memory management
    // -----------------------------------------------------------------------

    /// Creates a new GPU memory manager for the given process.
    ///
    /// # Panics
    ///
    /// Panics if `pid` is not registered.
    pub fn create_memory_manager(
        &self,
        pid: u64,
        cpu_memory_size: u64,
    ) -> crate::memory::MemoryManager {
        let registry = self.physical_memory_registry.read();
        let physical = registry
            .get(&pid)
            .unwrap_or_else(|| panic!("PID {pid} is not registered"));
        // The process's `PhysicalMemory` is shared (Arc): the registry keeps one
        // reference and the MemoryManager takes another, mirroring how C#
        // `MemoryManager` and the GPU context share the same `PhysicalMemory`.
        // The texture/buffer caches (which in C# live on `PhysicalMemory`) are
        // attached separately once a process begins submitting GPU work.
        let _ = cpu_memory_size;
        crate::memory::MemoryManager::new(Box::new(Arc::clone(physical)))
    }

    /// Registers a process's CPU memory for GPU access.
    ///
    /// # Panics
    ///
    /// Panics if `pid` is already registered.
    pub fn register_process(&self, pid: u64, cpu_memory: Box<dyn CpuMemoryBackend>) {
        let physical_memory = Arc::new(PhysicalMemory::new(cpu_memory));
        let mut registry = self.physical_memory_registry.write();
        assert!(
            !registry.contains_key(&pid),
            "PID {pid} was already registered"
        );
        registry.insert(pid, physical_memory);
    }

    /// Returns the registered [`PhysicalMemory`] for the given process, if any.
    ///
    /// The channel host resources (`BufferCache`/`TextureCache`, C#
    /// `PhysicalMemory.BufferCache` and the texture cache reached through
    /// `PhysicalMemory`) are constructed over this shared instance; see
    /// [`crate::engine::channel_context::ChannelProcessorContext`].
    #[must_use]
    pub fn physical_memory(&self, pid: u64) -> Option<Arc<PhysicalMemory>> {
        self.physical_memory_registry.read().get(&pid).cloned()
    }

    /// Returns the shared [`SupportBufferUpdater`] (C# `GpuContext.SupportBufferUpdater`).
    #[must_use]
    pub const fn support_buffer_updater(&self) -> &Mutex<SupportBufferUpdater> {
        &self.support_buffer_updater
    }

    /// Disposes context-owned GPU resources (mirrors C# `GpuContext.Dispose`).
    /// Explicitly breaks `TextureCache` parent/view/copy-dependency `Arc` cycles
    /// and shuts down the backend render thread so `VulkanDevice` tears down
    /// deterministically before process exit (preventing Linux NVIDIA driver
    /// `SIGSEGV` crashes during `libc::exit`).
    pub fn dispose(&self)
    where
        R: 'static,
    {
        self.cancel_shader_cache();
        self.support_buffer_updater.lock().dispose(&*self.renderer);
        let tex_caches: Vec<_> = self
            .texture_caches
            .lock()
            .drain()
            .map(|(_, tc)| tc)
            .collect();
        for tc in tex_caches {
            tc.lock().dispose();
        }
        let proc_caches: Vec<_> = self
            .process_caches
            .lock()
            .drain()
            .map(|(_, pc)| pc)
            .collect();
        for pc in proc_caches {
            if let Ok(typed) = pc.downcast::<ProcessGpuCaches<R>>() {
                typed.shader_cache.lock().stop_background_prewarm();
            }
        }
        {
            let mut guard = self.sync_actions.lock();
            guard.0.clear();
            guard.1.clear();
        }
        {
            let mut guard = self.syncpoint_actions.lock();
            guard.0.clear();
            guard.1.clear();
        }
        self.deferred_actions.lock().clear();
        self.buffer_migrations.lock().clear();
        self.physical_memory_registry.write().clear();
        self.renderer.flush_caches();
        self.renderer.shutdown();
    }

    /// Returns (creating on first use) the shared [`TextureCache`] for
    /// `physical_memory`.
    ///
    /// Shared between every GPU channel and [`present`](Self::present) so a
    /// framebuffer rendered by the 3D/2D/DMA engines is presented directly from
    /// its live host texture without a CPU round-trip, and software-rendered
    /// framebuffers still upload cleanly on first present.
    #[must_use]
    pub fn get_or_create_texture_cache(
        self: &Arc<Self>,
        physical_memory: &Arc<PhysicalMemory>,
    ) -> Arc<Mutex<TextureCache<R>>> {
        let key = Arc::as_ptr(physical_memory) as usize;
        let mut map = self.texture_caches.lock();
        if let Some(existing) = map.get(&key) {
            return Arc::clone(existing);
        }
        let mut tc = TextureCache::new(Arc::clone(self), Arc::clone(physical_memory));
        if self.capabilities.get().is_some() {
            let cpu_bytes = ryujinx_common::system_interop::total_physical_memory_bytes();
            tc.initialize(cpu_bytes);
        }
        let created = Arc::new(Mutex::new(tc));
        map.insert(key, Arc::clone(&created));
        created
    }

    /// Presents the next queued frame on [`window`](Self::window) to the host
    /// renderer's window surface.
    ///
    /// Mirrors C# `Ryujinx.Graphics.Gpu.Window.Present(Action)`:
    /// 1. Advances the GPU sequence number.
    /// 2. Dequeues the next [`PresentationTexture`](crate::window::PresentationTexture).
    /// 3. Invokes `acquire_callback`.
    /// 4. Looks up (or creates and synchronizes) the matching host texture in
    ///    the owning process's [`TextureCache`], scales and clamps the crop
    ///    rectangle, and submits it to `self.renderer().window().present(...)`.
    /// 5. Always invokes `release_callback` so the guest's `BufferQueue` slot is
    ///    never leaked.
    ///
    /// Returns `true` if a frame was dequeued and presented.
    pub fn present(self: &Arc<Self>, swap_buffers_callback: Box<dyn FnOnce() + Send>) -> bool
    where
        R: 'static,
    {
        self.advance_sequence_for_frame();

        let Some(mut pt) = self.window.dequeue_frame() else {
            return false;
        };
        let cur_frame = self.advance_frame();
        pt.info.ampere_gob = self.is_ampere();

        let mut auto_ceiling = self.config.res_scale;
        if self.config.target_4k {
            let crop_w = (pt.crop.right - pt.crop.left).abs();
            let crop_h = (pt.crop.bottom - pt.crop.top).abs();
            let vis_w = if crop_w > 0 { crop_w } else { pt.info.width };
            let vis_h = if crop_h > 0 { crop_h } else { pt.info.height };
            if vis_w >= 640 && vis_h >= 360 {
                let desired =
                    Self::compute_4k_target_scale(vis_w, vis_h, pt.info.width, pt.info.height);
                auto_ceiling = desired;
                if self.config.auto_performance_tune {
                    let seed = self.auto_perf.lock().take_4k_seed();
                    if seed || self.effective_res_scale() > desired + 0.01 {
                        self.set_effective_res_scale(desired);
                    }
                } else if (desired - self.effective_res_scale()).abs() > 0.01 {
                    self.set_effective_res_scale(desired);
                }
            }
        }
        if self.config.auto_performance_tune {
            let cur_scale = self.effective_res_scale();
            let (vram_used, vram_budget) = self.renderer.vram_usage_mib();
            let vram_spill = self.renderer.vram_spill_bytes();
            let pso_busy = self.renderer.is_foreground_pso_compiling();
            if let Some(next_scale) = self.auto_perf.lock().on_present(
                std::time::Instant::now(),
                self.config.auto_target_fps,
                auto_ceiling,
                cur_scale,
                vram_used,
                vram_budget,
                vram_spill,
                pso_busy,
            ) {
                self.set_effective_res_scale(next_scale);
                eprintln!(
                    "[auto-tune] dynamic res_scale {cur_scale:.2}x -> {next_scale:.2}x (target={}Hz, vram={vram_used}/{vram_budget} MiB)",
                    self.config.auto_target_fps,
                );
            }
        }

        (pt.acquire_callback)(&*pt.user_obj);

        let mut presented = false;
        if let Some(physical_memory) = self.physical_memory(pt.pid) {
            // Drain any finished shader compilations to the background disk cache writer.
            let key = Arc::as_ptr(&physical_memory) as usize;
            let shader_cache = {
                let map = self.process_caches.lock();
                map.get(&key)
                    .and_then(|c| Arc::clone(c).downcast::<ProcessGpuCaches<R>>().ok())
                    .map(|c| Arc::clone(&c.shader_cache))
            };
            if let Some(sc) = shader_cache {
                if let Some(mut guard) = sc.try_lock() {
                    guard.process_shader_cache_queue();
                }
            }
            let texture_cache = self.get_or_create_texture_cache(&physical_memory);
            let addr = pt.range.base_address();
            static GPU_TRACE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
            let trace = *GPU_TRACE.get_or_init(|| std::env::var_os("RYUJINX_GPU_TRACE").is_some());
            let before_count = if trace {
                texture_cache.lock().indexed_count()
            } else {
                0
            };
            let texture = {
                let mut tc = texture_cache.lock();
                let found = tc.find_present_texture(addr, &pt.info).or_else(|| {
                    tc.find_or_create_texture(
                        addr,
                        pt.info,
                        TextureSearchFlags::WITH_UPSCALE,
                        Some(pt.range.clone()),
                        0,
                    )
                });
                if let Some(ref tex) = found {
                    tex.touch_used_frame(cur_frame);
                }
                tc.proactive_frame_boundary_demote();
                found
            };
            if trace {
                let after_count = texture_cache.lock().indexed_count();
                eprintln!(
                    "[gpu-present] addr={addr:#x} len={:#x} size={}x{} fmt={:?} linear={} gob_y={} crop=({},{},{},{}) flip=({},{}) cache_cnt={before_count}->{after_count} has_data={}",
                    pt.range.total_size(),
                    pt.info.width,
                    pt.info.height,
                    pt.info.format_info.format,
                    pt.info.is_linear,
                    pt.info.gob_blocks_in_y,
                    pt.crop.left,
                    pt.crop.top,
                    pt.crop.right,
                    pt.crop.bottom,
                    pt.crop.flip_x,
                    pt.crop.flip_y,
                    texture.as_ref().is_some_and(|t| t.has_data()),
                );
            }

            if let Some(texture) = texture {
                texture.synchronize_memory();

                let scale = texture.scale_factor();
                let scale_extent = |v: i32| -> i32 {
                    let scaled = v as f32 * scale;
                    if (scaled - scaled.round()).abs() < 1e-3 {
                        scaled.round() as i32
                    } else {
                        scaled.ceil() as i32
                    }
                };
                let mut crop = ImageCrop {
                    left: (pt.crop.left as f32 * scale) as i32,
                    right: scale_extent(pt.crop.right),
                    top: (pt.crop.top as f32 * scale) as i32,
                    bottom: scale_extent(pt.crop.bottom),
                    flip_x: pt.crop.flip_x,
                    flip_y: pt.crop.flip_y,
                    is_stretched: pt.crop.is_stretched,
                    aspect_ratio_x: pt.crop.aspect_ratio_x,
                    aspect_ratio_y: pt.crop.aspect_ratio_y,
                };

                let tex_info = texture.info();
                if tex_info.width > pt.info.width || tex_info.height > pt.info.height {
                    if crop.top == 0 && crop.bottom == 0 {
                        crop.bottom = scale_extent(tex_info.height.min(pt.info.height));
                    }
                    if crop.left == 0 && crop.right == 0 {
                        crop.right = scale_extent(tex_info.width.min(pt.info.width));
                    }
                }

                if crate::frame_dump::is_active() {
                    let pid = crate::frame_dump::next_pass_id();
                    eprintln!("[frame-dump] PASS #{pid} PRESENT");
                    crate::frame_dump::dump_texture(pid, "PRESENT", &texture, true);
                }

                if let Some(host_tex) = texture.host_texture_guard() {
                    self.renderer
                        .window()
                        .present(&host_tex, crop, swap_buffers_callback);
                    presented = true;
                } else {
                    swap_buffers_callback();
                }
            } else {
                swap_buffers_callback();
            }
        } else {
            swap_buffers_callback();
        }

        (pt.release_callback)(&*pt.user_obj);
        if presented {
            crate::frame_dump::on_present();
        }
        presented
    }

    /// Returns (creating on first use) the shared per-process GPU caches for
    /// `physical_memory`, ensuring every channel belonging to the same guest
    /// process shares one [`BufferCache`], [`TextureCache`], and [`ShaderCache`].
    #[must_use]
    pub fn get_or_create_process_caches(
        &self,
        physical_memory: &Arc<PhysicalMemory>,
        create: impl FnOnce() -> ProcessGpuCaches<R>,
    ) -> Arc<ProcessGpuCaches<R>>
    where
        R: 'static,
    {
        let key = Arc::as_ptr(physical_memory) as usize;
        let mut map = self.process_caches.lock();
        if let Some(existing) = map.get(&key) {
            if let Ok(typed) = Arc::clone(existing).downcast::<ProcessGpuCaches<R>>() {
                return typed;
            }
        }
        let created = Arc::new(create());
        map.insert(key, Arc::clone(&created) as Arc<dyn Any + Send + Sync>);
        created
    }

    /// Unregisters a process, freeing its physical memory and cached GPU resources.
    pub fn unregister_process(&self, pid: u64) {
        let removed = {
            let mut registry = self.physical_memory_registry.write();
            registry.remove(&pid)
        };
        if let Some(phys) = removed {
            let key = Arc::as_ptr(&phys) as usize;
            self.process_caches.lock().remove(&key);
            self.texture_caches.lock().remove(&key);
        }
    }

    /// Returns `true` if the given process ID is registered.
    pub fn is_process_registered(&self, pid: u64) -> bool {
        self.physical_memory_registry.read().contains_key(&pid)
    }

    // -----------------------------------------------------------------------
    // Sequence / timing
    // -----------------------------------------------------------------------

    /// Advances the internal sequence number, forcing resource data updates.
    pub fn advance_sequence(&self) {
        self.sequence
            .fetch_add((1 << u32::BITS) | 1, Ordering::AcqRel);
    }

    /// [`Self::advance_sequence`] for the sake of a new frame, rather than because
    /// anything was written.
    fn advance_sequence_for_frame(&self) {
        self.guest_pool_barrier_gen.fetch_add(1, Ordering::AcqRel);
        self.guest_tex_pool_barrier_gen
            .fetch_add(1, Ordering::AcqRel);
        self.guest_cpu_write_gen.fetch_add(1, Ordering::AcqRel);
        self.advance_gpu_flush_epoch();
        self.sequence.fetch_add(1, Ordering::AcqRel);
    }

    /// Returns the current sequence number, and what it is made up of.
    pub fn sequence_point(&self) -> SequencePoint {
        let packed = self.sequence.load(Ordering::Acquire);
        SequencePoint {
            number: packed as u32 as i32,
            writes: (packed >> u32::BITS) as u32,
        }
    }

    /// Gets and increments the modification sequence number.
    pub fn get_modified_sequence(&self) -> i64 {
        self.modified_sequence.fetch_add(1, Ordering::AcqRel)
    }

    /// Gets the current GPU timestamp in Maxwell ticks.
    ///
    /// Guest timestamp starts at 0 rather than using the host epoch.
    #[inline]
    pub fn get_timestamp(&self) -> u64 {
        let mut ticks = convert_nanoseconds_to_ticks(PerformanceCounter::elapsed_nanoseconds())
            - self.first_timestamp;

        if self.fast_gpu_time {
            ticks /= 256;
        }

        ticks
    }

    // -----------------------------------------------------------------------
    // Sync actions
    // -----------------------------------------------------------------------

    /// Lock-free check for whether any non-syncpoint host sync action is
    /// currently pending.
    #[inline]
    #[must_use]
    pub fn has_pending_sync(&self) -> bool {
        self.pending_sync.load(Ordering::Acquire)
    }

    /// Marks that a GPU write targeted a buffer with guest readback history so
    /// the active engine eagerly fires a host sync on dispatch/copy completion.
    #[inline]
    pub fn set_pending_readback_sync(&self) {
        self.pending_readback_sync.store(true, Ordering::Release);
    }

    /// Lock-free check for whether a readback-tracked buffer write awaits an
    /// eager host sync.
    #[inline]
    #[must_use]
    pub fn has_pending_readback_sync(&self) -> bool {
        self.pending_readback_sync.load(Ordering::Acquire)
    }

    /// Clears the eager readback host-sync flag.
    #[inline]
    pub fn clear_pending_readback_sync(&self) {
        self.pending_readback_sync.store(false, Ordering::Release);
    }

    /// Lock-free check for whether any buffer migrations are waiting for
    /// cleanup on the next host sync.
    #[inline]
    #[must_use]
    pub fn has_buffer_migrations(&self) -> bool {
        self.has_buffer_migrations.load(Ordering::Acquire)
    }

    /// Registers a sync action to run the next time a syncpoint or barrier fires.
    ///
    /// If `syncpoint_only` is true, the action only runs on syncpoint increments.
    pub fn register_sync_action(
        &self,
        action: Box<dyn SyncActionHandler + Send>,
        syncpoint_only: bool,
    ) {
        if syncpoint_only {
            let mut actions = self.syncpoint_actions.lock();
            actions.0.push(action);
            self.has_syncpoint_actions.store(true, Ordering::Release);
        } else {
            let mut actions = self.sync_actions.lock();
            actions.0.push(action);
            self.has_sync_actions.store(true, Ordering::Release);
            self.pending_sync.store(true, Ordering::Release);
        }
    }

    /// Registers a buffer migration for cleanup when its sync completes.
    pub fn register_buffer_migration(&self, migration: Arc<BufferMigration>) {
        let mut migrations = self.buffer_migrations.lock();
        migrations.push(migration);
        self.has_buffer_migrations.store(true, Ordering::Release);
    }

    /// Creates a host sync object if there are pending sync actions.
    ///
    /// Runs pre-actions, creates a sync in the renderer, increments the sync
    /// number, then runs post-actions.
    pub fn create_host_sync_if_needed(&self, flags: HostSyncFlags) {
        let syncpoint = flags.contains(HostSyncFlags::SYNCPOINT);
        let strict = flags.contains(HostSyncFlags::STRICT);
        let force = flags.contains(HostSyncFlags::FORCE);
        let diag = crate::engine::threed::semaphore_updater::sem_diag::enabled();

        // Clean up completed buffer migrations (lock-free skip when empty).
        if self.has_buffer_migrations.load(Ordering::Acquire) {
            let t_mig = diag.then(std::time::Instant::now);
            let mut migrations = self.buffer_migrations.lock();
            if !migrations.is_empty() {
                let current_sync = self.renderer.get_current_sync();
                migrations.retain(|m| {
                    let diff = current_sync as i64 - m.sync_number as i64;
                    if diff >= 0 {
                        m.dispose();
                        false
                    } else {
                        true
                    }
                });
            }
            if migrations.is_empty() {
                self.has_buffer_migrations.store(false, Ordering::Release);
            }
            drop(migrations);
            if let Some(t) = t_mig {
                crate::engine::threed::semaphore_updater::sem_diag::record_host_sync_mig(
                    u64::try_from(t.elapsed().as_nanos()).unwrap_or(u64::MAX),
                );
            }
        }

        // Consumed up front: a guest thread may register an action while the ones
        // below run, and clearing the flag afterwards would strand it. Guarded
        // with an Acquire load so the overwhelmingly common `!pending_sync` path
        // avoids an unconditional `LOCK XCHG` on every semaphore release.
        if self.pending_readback_sync.load(Ordering::Acquire) {
            self.pending_readback_sync.store(false, Ordering::Release);
        }
        let pending = self.pending_sync.load(Ordering::Acquire)
            && self.pending_sync.swap(false, Ordering::AcqRel);
        let has_syncpoint_actions = syncpoint && self.has_syncpoint_actions.load(Ordering::Acquire);

        if force || pending || has_syncpoint_actions {
            let t_pre = diag.then(std::time::Instant::now);
            // Swap out queued actions so guest CPU fault handlers registering
            // new actions never block on `sync_actions` while pre/post actions
            // execute `mprotect` or readback copies.
            let mut local_actions = if pending || self.has_sync_actions.load(Ordering::Acquire) {
                let mut guard = self.sync_actions.lock();
                let taken = if guard.0.is_empty() {
                    Vec::new()
                } else {
                    let mut spare = std::mem::take(&mut guard.1);
                    spare.clear();
                    std::mem::replace(&mut guard.0, spare)
                };
                self.has_sync_actions.store(false, Ordering::Release);
                taken
            } else {
                Vec::new()
            };
            let mut local_sp_actions = if self.has_syncpoint_actions.load(Ordering::Acquire) {
                let mut guard = self.syncpoint_actions.lock();
                let taken = if guard.0.is_empty() {
                    Vec::new()
                } else {
                    let mut spare = std::mem::take(&mut guard.1);
                    spare.clear();
                    std::mem::replace(&mut guard.0, spare)
                };
                self.has_syncpoint_actions.store(false, Ordering::Release);
                taken
            } else {
                Vec::new()
            };
            let action_count = (local_actions.len() + local_sp_actions.len()) as u64;

            let mut effective_strict = strict;
            // Run ALL pre-actions first so trailing buffers in a multi-buffer
            // host sync cannot re-set `written_since_submit` on
            // `READBACK_SUBMIT_PACER` after an earlier action consumed a token.
            local_actions.retain_mut(|action| !action.sync_pre_action(syncpoint));
            // Run pre-actions on syncpoint_actions.
            for action in &mut local_sp_actions {
                action.sync_pre_action(syncpoint);
            }
            if !effective_strict {
                for action in &local_actions {
                    if action.prefers_strict_sync() {
                        effective_strict = true;
                        break;
                    }
                }
            }
            let pre_ns = t_pre.map_or(0, |t| {
                u64::try_from(t.elapsed().as_nanos()).unwrap_or(u64::MAX)
            });

            let t_create = diag.then(std::time::Instant::now);
            let current_sync = self.sync_number.load(Ordering::Acquire);
            // Ahead of the sync itself, which may retire at any time once it exists.
            self.record_bda_epoch_at_sync(current_sync);
            if effective_strict {
                // Clear `written_since_submit` across all readback pacer tiers
                // whenever this sync submits strictly (including caller-strict
                // syncpoints and texture-triggered strict syncs) so the next
                // unrelated non-strict sync never steals a token.
                crate::memory::buffer::note_readback_submitted();
                crate::image::texture::note_linear_readback_submitted();
            }
            self.renderer.create_sync(current_sync, effective_strict);
            if effective_strict {
                self.advance_gpu_flush_epoch();
            }
            // Ahead of the post-actions: `Buffer::armed_sync` relies on them seeing a
            // number past the one that was just created.
            self.sync_number.fetch_add(1, Ordering::AcqRel);
            let create_ns = t_create.map_or(0, |t| {
                u64::try_from(t.elapsed().as_nanos()).unwrap_or(u64::MAX)
            });

            let t_post = diag.then(std::time::Instant::now);
            // Run post-actions across sync_actions and syncpoint_actions,
            // coalescing all buffer reprotects into one shared ReprotectBatch.
            run_post_sync_actions(&mut local_actions, &mut local_sp_actions, syncpoint);

            // Re-insert any surviving actions ahead of concurrently registered
            // ones, or recycle the emptied Vec buffer into `guard.1` to avoid
            // malloc/free churn across fired host syncs.
            finish_sync_action_list(&self.sync_actions, &self.has_sync_actions, local_actions);
            finish_sync_action_list(
                &self.syncpoint_actions,
                &self.has_syncpoint_actions,
                local_sp_actions,
            );
            if let Some(t) = t_post {
                let post_ns = u64::try_from(t.elapsed().as_nanos()).unwrap_or(u64::MAX);
                crate::engine::threed::semaphore_updater::sem_diag::record_host_sync(
                    action_count,
                    effective_strict,
                    pre_ns,
                    create_ns,
                    post_ns,
                );
            }
        }
    }

    // -----------------------------------------------------------------------
    // Deferred actions
    // -----------------------------------------------------------------------

    /// Enqueues an action to run on the render thread.
    pub fn enqueue_deferred_action(&self, action: Box<dyn FnOnce() + Send>) {
        self.deferred_actions.lock().push_back(action);
    }

    /// Runs all pending deferred actions, returning whether there were any.
    ///
    /// This must be called from the render thread.
    pub fn run_deferred_actions(&self) -> bool {
        let mut queue = self.deferred_actions.lock();
        let any = !queue.is_empty();
        while let Some(action) = queue.pop_front() {
            action();
        }
        any
    }

    // -----------------------------------------------------------------------
    // Thread management
    // -----------------------------------------------------------------------

    /// Sets the current thread as the GPU thread and populates host capabilities.
    pub fn set_gpu_thread(&self) {
        *self.gpu_thread.lock() = Some(thread::current().id());
        let _ = self.capabilities.set(self.renderer.get_capabilities());
    }

    /// Returns `true` if the current thread is the GPU thread.
    pub fn is_gpu_thread(&self) -> bool {
        self.gpu_thread
            .lock()
            .is_some_and(|id| id == thread::current().id())
    }
}

// ---------------------------------------------------------------------------
// Free functions
// ---------------------------------------------------------------------------

/// Converts nanoseconds to Maxwell GPU ticks (614400000 Hz).
#[inline]
#[allow(clippy::cast_lossless)] // `u128::from` is not const on MSRV 1.85.
const fn convert_nanoseconds_to_ticks(nanoseconds: u64) -> u64 {
    if nanoseconds <= NS_TO_TICKS_FAST_MAX {
        return ((nanoseconds as u128 * NS_TO_TICKS_MULT_64 as u128) >> 64) as u64;
    }
    let divided = nanoseconds / NS_TO_TICKS_DENOMINATOR;
    let rounded = divided * NS_TO_TICKS_DENOMINATOR;
    let error_bias = (nanoseconds - rounded) * NS_TO_TICKS_NUMERATOR / NS_TO_TICKS_DENOMINATOR;
    divided * NS_TO_TICKS_NUMERATOR + error_bias
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use ryujinx_graphics_gal::enums::*;
    use ryujinx_graphics_gal::traits::*;
    use ryujinx_graphics_gal::types::*;

    // -- Minimal mock renderer --

    pub struct MockRenderer {
        syncs_created: Mutex<Vec<(u64, bool)>>,
        /// See [`Self::set_compressing`].
        is_compressing: AtomicBool,
        textures_created: AtomicU32,
        /// See [`Self::set_exposing_addresses`].
        is_exposing_addresses: AtomicBool,
        buffers_created: AtomicU32,
    }

    /// A call that decides what shaders see when they read buffers.
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub enum BufferCall {
        /// `Renderer::set_buffer_data`.
        HostWrite,
        /// `Renderer::set_buffer_data_engine`.
        EngineWrite,
        /// `Renderer::set_buffer_data_cpu_sync`.
        CpuWrite,
        /// `Pipeline::publish_buffer_writes`.
        Publish,
    }

    thread_local! {
        static BUFFER_CALLS: std::cell::RefCell<Vec<BufferCall>> =
            const { std::cell::RefCell::new(Vec::new()) };
    }

    fn note_buffer_call(call: BufferCall) {
        BUFFER_CALLS.with_borrow_mut(|calls| calls.push(call));
    }

    /// The [`BufferCall`]s of this thread since the last time.
    pub fn take_buffer_calls() -> Vec<BufferCall> {
        BUFFER_CALLS.take()
    }

    impl MockRenderer {
        pub(crate) fn new() -> Self {
            Self {
                syncs_created: Mutex::new(Vec::new()),
                is_compressing: AtomicBool::new(false),
                textures_created: AtomicU32::new(0),
                is_exposing_addresses: AtomicBool::new(false),
                buffers_created: AtomicU32::new(0),
            }
        }

        /// Makes new color textures support only what is asked for, like a backend that
        /// keeps the framebuffer compression of the hardware.
        pub(crate) fn set_compressing(&self) {
            self.is_compressing.store(true, Ordering::Relaxed);
        }

        /// Gives buffers a handle and a device address, for shaders to read them through.
        pub(crate) fn set_exposing_addresses(&self) {
            self.is_exposing_addresses.store(true, Ordering::Relaxed);
        }

        /// How many textures were created, without views.
        pub(crate) fn textures_created(&self) -> u32 {
            self.textures_created.load(Ordering::Relaxed)
        }
    }

    // Dummy associated types for mock renderer.
    pub struct MockPipeline;
    pub struct MockWindow;
    /// Mock texture with interior-mutable backing storage, so `set_data` /
    /// `get_data` round-trip data exactly like a real host texture. The texture
    /// upload (`synchronize_full`) and flush (`flush_texture_data_to_guest`)
    /// paths use this to validate the full guest -> host -> guest round-trip.
    #[derive(Clone)]
    pub struct MockTexture {
        width: i32,
        height: i32,
        samples: i32,
        format: ryujinx_graphics_gal::Format,
        /// Format of the texture that this is a view of, if it is one.
        storage_format: ryujinx_graphics_gal::Format,
        caps: TextureHostCaps,
        data: Arc<Mutex<Vec<u8>>>,
        sparse: Arc<Mutex<MockSparseCalls>>,
    }

    /// Layers, levels and rectangles that the sparse methods of a [`MockTexture`] got.
    #[derive(Default)]
    pub struct MockSparseCalls {
        pub uploaded: Vec<(i32, i32, Rectangle<i32>)>,
        pub unbound: Vec<(i32, i32, Rectangle<i32>)>,
        /// What the next `take_failed_sparse_regions` returns.
        pub failed: Vec<(i32, i32, Rectangle<i32>)>,
    }

    const ALL_CAPS: TextureHostCaps = TextureHostCaps {
        force_storage_usage: true,
        force_unrestricted_mutable: true,
        prefer_system_memory: false,
    };

    impl Default for MockTexture {
        fn default() -> Self {
            Self {
                width: 1,
                height: 1,
                samples: 1,
                format: ryujinx_graphics_gal::Format::R8G8B8A8Unorm,
                storage_format: ryujinx_graphics_gal::Format::R8G8B8A8Unorm,
                caps: ALL_CAPS,
                data: Arc::new(Mutex::new(Vec::new())),
                sparse: Arc::default(),
            }
        }
    }

    impl MockTexture {
        fn from_info(info: &TextureCreateInfo, caps: TextureHostCaps) -> Self {
            Self {
                width: info.width.max(1),
                height: info.height.max(1),
                samples: info.samples,
                format: info.format,
                storage_format: info.format,
                caps,
                data: Arc::new(Mutex::new(Vec::new())),
                sparse: Arc::default(),
            }
        }

        pub(crate) const fn format(&self) -> ryujinx_graphics_gal::Format {
            self.format
        }

        pub(crate) fn sparse_calls(&self) -> parking_lot::MutexGuard<'_, MockSparseCalls> {
            self.sparse.lock()
        }
    }
    pub struct MockProgram;
    pub struct MockSampler;
    pub struct MockCounterEvent;
    pub struct MockImageArray;
    pub struct MockTextureArray;

    // -- Pipeline --

    impl Pipeline for MockPipeline {
        type Texture = MockTexture;
        type Sampler = MockSampler;
        type Program = MockProgram;
        type CounterEvent = MockCounterEvent;
        type ImageArray = MockImageArray;
        type TextureArray = MockTextureArray;

        fn barrier(&self) {}
        fn begin_transform_feedback(&self, _topology: PrimitiveTopology) {}
        fn clear_buffer(&self, _dest: BufferHandle, _offset: i32, _size: i32, _value: u32) {}
        fn clear_render_target_color(
            &self,
            _index: i32,
            _layer: i32,
            _layer_count: i32,
            _component_mask: u32,
            _color: ColorF,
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
            _src: BufferHandle,
            _dst: BufferHandle,
            _src_offset: i32,
            _dst_offset: i32,
            _size: i32,
        ) {
        }
        fn dispatch_compute(&self, _groups_x: i32, _groups_y: i32, _groups_z: i32) {}
        fn draw(
            &self,
            _vertex_count: i32,
            _instance_count: i32,
            _first_vertex: i32,
            _first_instance: i32,
        ) {
        }
        fn draw_indexed(
            &self,
            _index_count: i32,
            _instance_count: i32,
            _first_index: i32,
            _first_vertex: i32,
            _first_instance: i32,
        ) {
        }
        fn draw_indexed_indirect(&self, _indirect_buffer: BufferRange) {}
        fn draw_indexed_indirect_count(
            &self,
            _indirect_buffer: BufferRange,
            _parameter_buffer: BufferRange,
            _max_draw_count: i32,
            _stride: i32,
        ) {
        }
        fn draw_indirect(&self, _indirect_buffer: BufferRange) {}
        fn draw_indirect_count(
            &self,
            _indirect_buffer: BufferRange,
            _parameter_buffer: BufferRange,
            _max_draw_count: i32,
            _stride: i32,
        ) {
        }
        fn draw_texture(
            &self,
            _texture: &Self::Texture,
            _sampler: &Self::Sampler,
            _src_region: Extents2DF,
            _dst_region: Extents2DF,
        ) {
        }
        fn end_transform_feedback(&self) {}
        fn set_alpha_test(&self, _enable: bool, _reference: f32, _op: CompareOp) {}
        fn set_blend_state_advanced(&self, _blend: AdvancedBlendDescriptor) {}
        fn set_blend_state(&self, _index: i32, _blend: BlendDescriptor) {}
        fn set_depth_bias(
            &self,
            _enables: PolygonModeMask,
            _factor: f32,
            _units: f32,
            _clamp: f32,
        ) {
        }
        fn set_depth_clamp(&self, _clamp: bool) {}
        fn set_depth_mode(&self, _mode: DepthMode) {}
        fn set_depth_test(&self, _depth_test: DepthTestDescriptor) {}
        fn set_face_culling(&self, _enable: bool, _face: Face) {}
        fn set_front_face(&self, _front_face: FrontFace) {}
        fn set_index_buffer(&self, _buffer: BufferRange, _index_type: IndexType) {}
        fn set_image(&self, _stage: ShaderStage, _binding: i32, _texture: &Self::Texture) {}
        fn set_image_array(&self, _stage: ShaderStage, _binding: i32, _array: &Self::ImageArray) {}
        fn set_image_array_separate(
            &self,
            _stage: ShaderStage,
            _set_index: i32,
            _array: &Self::ImageArray,
        ) {
        }
        fn set_line_parameters(&self, _width: f32, _smooth: bool) {}
        fn set_logic_op_state(&self, _enable: bool, _op: LogicalOp) {}
        fn set_multisample_state(&self, _multisample: MultisampleDescriptor) {}
        fn set_patch_parameters(&self, _vertices: i32, _outer_level: &[f32], _inner_level: &[f32]) {
        }
        fn set_point_parameters(
            &self,
            _size: f32,
            _is_program_point_size: bool,
            _enable_point_sprite: bool,
            _origin: Origin,
        ) {
        }
        fn set_polygon_mode(&self, _front_mode: PolygonMode, _back_mode: PolygonMode) {}
        fn set_primitive_restart(&self, _enable: bool, _index: i32) {}
        fn set_primitive_topology(&self, _topology: PrimitiveTopology) {}
        fn set_program(&self, _program: &Self::Program) {}
        fn set_rasterizer_discard(&self, _discard: bool) {}
        fn set_render_target_color_masks(&self, _component_mask: &[u32]) {}
        fn set_render_targets(
            &self,
            _colors: &[Option<&Self::Texture>],
            _depth_stencil: Option<&Self::Texture>,
        ) {
        }
        fn set_scissors(&self, _regions: &[Rectangle<i32>]) {}
        fn set_stencil_test(&self, _stencil_test: StencilTestDescriptor) {}
        fn set_storage_buffers(&self, _buffers: &[BufferAssignment]) {}
        fn set_texture_and_sampler(
            &self,
            _stage: ShaderStage,
            _binding: i32,
            _texture: &Self::Texture,
            _sampler: Option<&Self::Sampler>,
        ) {
        }
        fn set_texture_array(
            &self,
            _stage: ShaderStage,
            _binding: i32,
            _array: &Self::TextureArray,
        ) {
        }
        fn set_texture_array_separate(
            &self,
            _stage: ShaderStage,
            _set_index: i32,
            _array: &Self::TextureArray,
        ) {
        }
        fn set_transform_feedback_buffers(&self, _buffers: &[BufferRange]) {}
        fn set_uniform_buffers(&self, _buffers: &[BufferAssignment]) {}
        fn set_user_clip_distance(&self, _index: i32, _enable_clip: bool) {}
        fn set_vertex_attribs(&self, _vertex_attribs: &[VertexAttribDescriptor]) {}
        fn set_vertex_buffers(&self, _vertex_buffers: &[VertexBufferDescriptor]) {}
        fn set_viewports(&self, _viewports: &[Viewport]) {}
        fn texture_barrier(&self) {}
        fn texture_barrier_tiled(&self) {}
        fn publish_buffer_writes(&self) {
            note_buffer_call(BufferCall::Publish);
        }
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

    // -- Window --

    impl Window for MockWindow {
        type Texture = MockTexture;

        fn present(
            &self,
            _texture: &Self::Texture,
            _crop: ImageCrop,
            _swap_buffers: Box<dyn FnOnce() + Send>,
        ) {
        }
        fn set_size(&self, _width: i32, _height: i32) {}
        fn change_vsync_mode(&self, _mode: VSyncMode) {}
        fn set_anti_aliasing(&self, _anti_aliasing: AntiAliasing) {}
        fn set_scaling_filter(&self, _filter_type: ScalingFilter) {}
        fn set_scaling_filter_level(&self, _level: f32) {}
        fn set_color_space_passthrough(&self, _enabled: bool) {}
    }

    // -- Texture --

    impl Texture for MockTexture {
        fn width(&self) -> i32 {
            self.width
        }
        fn height(&self) -> i32 {
            self.height
        }
        fn has_storage_usage(&self) -> bool {
            self.caps.force_storage_usage
        }
        fn has_unrestricted_views(&self) -> bool {
            self.caps.force_unrestricted_mutable
        }
        fn is_system_memory(&self) -> bool {
            self.caps.prefer_system_memory
        }
        fn copy_to(&self, dest: &Self, _first_layer: i32, _first_level: i32) {
            assert_eq!(self.samples, dest.samples);
            let data = self.get_data();
            dest.set_data(data);
        }
        fn copy_to_layer(
            &self,
            dest: &Self,
            _src_layer: i32,
            _dst_layer: i32,
            _src_level: i32,
            _dst_level: i32,
        ) {
            if self.samples != dest.samples && !self.format.is_depth_or_stencil() {
                assert!(self.has_unrestricted_views() && dest.has_unrestricted_views());
                assert!(dest.samples != 1 || dest.has_storage_usage());
            }
        }
        fn copy_to_region(
            &self,
            _dest: &Self,
            _src_region: Extents2D,
            _dst_region: Extents2D,
            _linear_filter: bool,
        ) {
        }
        fn copy_to_buffer(&self, _range: BufferRange, _layer: i32, _level: i32, _stride: i32) {}
        fn create_view(
            &self,
            info: TextureCreateInfo,
            _first_layer: i32,
            _first_level: i32,
        ) -> Self {
            assert!(
                self.has_unrestricted_views()
                    || info.format.is_same_or_srgb_twin(self.storage_format),
                "a {:?} view of {:?} is not allowed",
                info.format,
                self.storage_format
            );
            Self {
                width: info.width.max(1),
                height: info.height.max(1),
                samples: info.samples,
                format: info.format,
                storage_format: self.storage_format,
                caps: self.caps,
                data: Arc::clone(&self.data),
                sparse: Arc::clone(&self.sparse),
            }
        }
        fn get_data(&self) -> Vec<u8> {
            self.data.lock().clone()
        }
        fn get_data_layer_level(&self, _layer: i32, _level: i32) -> Vec<u8> {
            self.data.lock().clone()
        }
        fn set_data(&self, data: Vec<u8>) {
            *self.data.lock() = data;
        }
        fn set_data_layer_level(&self, _data: Vec<u8>, _layer: i32, _level: i32) {}
        fn set_data_region(
            &self,
            _data: Vec<u8>,
            _layer: i32,
            _level: i32,
            _region: Rectangle<i32>,
        ) {
        }
        fn upload_sparse_regions(&self, regions: Vec<(i32, i32, Rectangle<i32>, Vec<u8>)>) {
            let regions = regions.into_iter();
            let uploaded = regions.map(|(layer, level, region, _)| (layer, level, region));
            self.sparse.lock().uploaded.extend(uploaded);
        }
        fn unbind_sparse_regions(&self, regions: Vec<(i32, i32, Rectangle<i32>)>) {
            self.sparse.lock().unbound.extend(regions);
        }
        fn take_failed_sparse_regions(&self) -> Vec<(i32, i32, Rectangle<i32>)> {
            std::mem::take(&mut self.sparse.lock().failed)
        }
        fn set_storage(&self, _buffer: BufferRange) {}
        fn release(&self) {}
    }

    // -- Program --

    impl Program for MockProgram {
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

    // -- Sampler --

    impl Sampler for MockSampler {}

    // -- CounterEvent --

    impl CounterEvent for MockCounterEvent {
        fn invalid(&self) -> bool {
            false
        }
        fn set_invalid(&self, _value: bool) {}
        fn reserve_for_host_access(&self) -> bool {
            true
        }
        fn flush(&self) {}
        fn poll_result(&self) -> Option<u64> {
            None
        }
    }

    // -- ImageArray --

    impl ImageArray for MockImageArray {
        type Texture = MockTexture;
        fn set_images(&self, _index: i32, _images: &[&Self::Texture]) {}
    }

    // -- TextureArray --

    impl TextureArray for MockTextureArray {
        type Texture = MockTexture;
        type Sampler = MockSampler;
        fn set_samplers(&self, _index: i32, _samplers: &[&Self::Sampler]) {}
        fn set_textures(&self, _index: i32, _textures: &[&Self::Texture]) {}
    }

    // -- Renderer --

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
        fn initialize(&mut self, _log_level: GraphicsDebugLevel) {}
        fn background_context_action(
            &self,
            _action: Box<dyn FnOnce() + Send>,
            _always_background: bool,
        ) {
        }
        fn create_buffer(&self, _size: i32, _access: BufferAccess) -> BufferHandle {
            if !self.is_exposing_addresses.load(Ordering::Relaxed) {
                return BufferHandle::from_raw(0);
            }
            let created = self.buffers_created.fetch_add(1, Ordering::Relaxed);
            BufferHandle::from_raw(u64::from(created) + 1)
        }
        fn get_buffer_device_address(&self, buffer: BufferHandle) -> u64 {
            buffer.as_raw() << 32
        }
        fn create_buffer_from_host(&self, _pointer: *const u8, _size: i32) -> BufferHandle {
            BufferHandle::from_raw(0)
        }
        fn create_buffer_from_host_memory(&self, _host_ptr: usize, size: i32) -> BufferHandle {
            self.create_buffer(size, BufferAccess::DEFAULT)
        }
        fn create_buffer_sparse(&self, _storage_buffers: &[BufferRange]) -> BufferHandle {
            BufferHandle::from_raw(0)
        }
        fn create_image_array(&self, _size: i32, _is_buffer: bool) -> Self::ImageArray {
            MockImageArray
        }
        fn create_program(&self, _shaders: &[ShaderSource], _info: ShaderInfo) -> Self::Program {
            MockProgram
        }
        fn create_sampler(&self, _info: SamplerCreateInfo) -> Self::Sampler {
            MockSampler
        }
        fn create_texture(&self, info: TextureCreateInfo) -> Self::Texture {
            self.create_texture_with_caps(info, false, TextureHostCaps::default())
        }
        fn create_texture_with_caps(
            &self,
            info: TextureCreateInfo,
            _is_sampled: bool,
            caps: TextureHostCaps,
        ) -> Self::Texture {
            self.textures_created.fetch_add(1, Ordering::Relaxed);
            let is_restricted = self.is_compressing.load(Ordering::Relaxed)
                && info.block_width == 1
                && !info.format.is_depth_or_stencil();
            let eff_caps = if is_restricted {
                caps
            } else {
                TextureHostCaps {
                    prefer_system_memory: caps.prefer_system_memory,
                    ..ALL_CAPS
                }
            };
            MockTexture::from_info(&info, eff_caps)
        }
        fn create_texture_array(&self, _size: i32, _is_buffer: bool) -> Self::TextureArray {
            MockTextureArray
        }
        fn prepare_host_mapping(&self, _address: usize, _size: u64) -> bool {
            true
        }
        fn create_sync(&self, id: u64, strict: bool) {
            self.syncs_created.lock().push((id, strict));
        }
        fn delete_buffer(&self, _buffer: BufferHandle) {}
        fn get_buffer_data(&self, _buffer: BufferHandle, _offset: i32, _size: i32) -> Vec<u8> {
            Vec::new()
        }
        fn get_capabilities(&self) -> Capabilities {
            Capabilities {
                supports_buffer_device_address: self.is_exposing_addresses.load(Ordering::Relaxed),
                ..Capabilities::default()
            }
        }
        fn get_current_sync(&self) -> u64 {
            0
        }
        fn get_hardware_info(&self) -> HardwareInfo {
            HardwareInfo {
                gpu_vendor: String::new(),
                gpu_model: String::new(),
                gpu_driver: String::new(),
            }
        }
        fn load_program_binary(
            &self,
            _program_binary: &[u8],
            _has_fragment_shader: bool,
            _info: ShaderInfo,
        ) -> Self::Program {
            MockProgram
        }
        fn set_buffer_data(&self, _buffer: BufferHandle, _offset: i32, _data: &[u8]) {
            note_buffer_call(BufferCall::HostWrite);
        }
        fn set_buffer_data_engine(&self, _buffer: BufferHandle, _offset: i32, _data: &[u8]) {
            note_buffer_call(BufferCall::EngineWrite);
        }
        fn set_buffer_data_cpu_sync(&self, _buffer: BufferHandle, _offset: i32, _data: &[u8]) {
            note_buffer_call(BufferCall::CpuWrite);
        }
        fn update_counters(&self) {}
        fn pre_frame(&self) {}
        fn report_counter(
            &self,
            _counter_type: CounterType,
            _divisor: f32,
            _host_reserved: bool,
        ) -> Self::CounterEvent {
            MockCounterEvent
        }
        fn reset_counter(&self, _counter_type: CounterType) {}
        fn wait_sync(&self, _id: u64) {}
        fn set_interrupt_action(&self, _action: Box<Self::InterruptAction>) {}
        fn screenshot(&self) -> Option<ScreenCaptureImageInfo> {
            None
        }
    }

    fn make_ctx() -> GpuContext<MockRenderer> {
        GpuContext::new(
            MockRenderer::new(),
            GraphicsConfig::default(),
            DirtyHacks::default(),
        )
    }

    /// Public test helper for cross-module tests.
    pub fn make_test_gpu_context() -> GpuContext<MockRenderer> {
        make_ctx()
    }

    // -- Tick conversion --

    #[test]
    fn ns_to_ticks_zero() {
        assert_eq!(convert_nanoseconds_to_ticks(0), 0);
    }

    #[test]
    fn ns_to_ticks_one_second() {
        // 1 billion ns = 614400000 ticks.
        assert_eq!(convert_nanoseconds_to_ticks(1_000_000_000), 614_400_000);
    }

    #[test]
    fn ns_to_ticks_small_value() {
        // 625 ns should give exactly 384 ticks.
        assert_eq!(convert_nanoseconds_to_ticks(625), 384);
    }

    #[test]
    fn ns_to_ticks_bit_exact_across_boundaries_and_u64_max() {
        let exact = |ns: u64| {
            ((u128::from(ns) * u128::from(NS_TO_TICKS_NUMERATOR))
                / u128::from(NS_TO_TICKS_DENOMINATOR)) as u64
        };
        // All small values covering multiple 625-ns periods.
        for ns in 0..=4096u64 {
            assert_eq!(convert_nanoseconds_to_ticks(ns), exact(ns), "ns={ns}");
        }
        // 1-year uptime and powers of two up to 2^63.
        let one_year_ns: u64 = 365 * 86_400 * 1_000_000_000;
        assert_eq!(
            convert_nanoseconds_to_ticks(one_year_ns),
            exact(one_year_ns)
        );
        for shift in 0..64u32 {
            let ns = 1u64 << shift;
            assert_eq!(convert_nanoseconds_to_ticks(ns), exact(ns), "2^{shift}");
            assert_eq!(
                convert_nanoseconds_to_ticks(ns - 1),
                exact(ns - 1),
                "2^{shift}-1"
            );
        }
        // Dense sweep straddling the Q64 fast-path boundary (`NS_TO_TICKS_FAST_MAX`).
        for ns in (NS_TO_TICKS_FAST_MAX - 1024)..=(NS_TO_TICKS_FAST_MAX + 1024) {
            assert_eq!(
                convert_nanoseconds_to_ticks(ns),
                exact(ns),
                "boundary ns={ns:#x}"
            );
        }
        // Dense sweep up to and including `u64::MAX`.
        for ns in (u64::MAX - 1024)..=u64::MAX {
            assert_eq!(
                convert_nanoseconds_to_ticks(ns),
                exact(ns),
                "max ns={ns:#x}"
            );
        }
    }

    #[test]
    fn pool_barrier_gen_bumps_isolate_sampler_and_texture_header_caches() {
        let ctx = make_ctx();
        let s0 = ctx.guest_pool_barrier_gen();
        let t0 = ctx.guest_tex_pool_barrier_gen();

        // Sampler-only bump leaves texture-header generation untouched.
        ctx.bump_guest_sampler_pool_barrier_gen();
        assert_eq!(ctx.guest_pool_barrier_gen(), s0 + 1);
        assert_eq!(ctx.guest_tex_pool_barrier_gen(), t0);

        // Texture-header-only bump leaves sampler generation untouched.
        ctx.bump_guest_tex_pool_barrier_gen();
        assert_eq!(ctx.guest_pool_barrier_gen(), s0 + 1);
        assert_eq!(ctx.guest_tex_pool_barrier_gen(), t0 + 1);

        // Combined bump advances both generations.
        ctx.bump_guest_pool_barrier_gen();
        assert_eq!(ctx.guest_pool_barrier_gen(), s0 + 2);
        assert_eq!(ctx.guest_tex_pool_barrier_gen(), t0 + 2);
    }

    // -- Sequence / timing --

    #[test]
    fn sequence_number_advances() {
        let ctx = make_ctx();
        assert_eq!(ctx.sequence_number(), 0);
        ctx.advance_sequence();
        assert_eq!(ctx.sequence_number(), 1);
        ctx.advance_sequence();
        assert_eq!(ctx.sequence_number(), 2);
    }

    #[test]
    fn new_frames_advance_the_sequence_without_a_write() {
        let ctx = Arc::new(make_ctx());
        ctx.advance_sequence();
        let before = ctx.sequence_point();
        assert_eq!((before.number, before.writes), (1, 1));

        // Resources are looked at again either way.
        ctx.present(Box::new(|| {}));
        let after = ctx.sequence_point();
        assert_eq!((after.number, after.writes), (2, 1));
        assert_eq!(ctx.sequence_number(), 2);

        // When the number wraps around, it is taken for a write rather than for nothing.
        for advance in [
            GpuContext::advance_sequence,
            GpuContext::advance_sequence_for_frame,
        ] {
            ctx.sequence.store(u64::from(u32::MAX), Ordering::Relaxed);
            advance(&ctx);
            assert_eq!(ctx.sequence_number(), 0);
            assert_ne!(ctx.sequence_point().writes, 0);
        }
    }

    #[test]
    fn guest_writes_are_published_once_after_each_barrier_or_search() {
        let ctx = make_ctx();
        let mut published = 0;
        let mut publishes = |has_searched| {
            ctx.publish_guest_writes(&mut published, has_searched);
            take_buffer_calls().len()
        };
        let _ = take_buffer_calls();
        assert_eq!(publishes(false), 1, "first draw of the channel");
        assert_eq!(publishes(false), 0);

        // Several barriers in a row are as good as one.
        ctx.note_guest_barrier(GuestBarrier::CacheInvalidate);
        ctx.note_guest_barrier(GuestBarrier::WaitForIdle);
        assert_eq!(publishes(false), 1);
        assert_eq!(publishes(false), 0);

        // What the guest CPU wrote may only be uploaded after the draw that accounted for
        // the barrier.
        assert_eq!(publishes(true), 1);
        ctx.note_guest_barrier(GuestBarrier::Submission);
        assert_eq!(publishes(true), 1);
        assert_eq!(publishes(false), 0);

        // Draws of another channel do not make up for those of this one.
        ctx.note_guest_barrier(GuestBarrier::Compute);
        ctx.publish_guest_writes(&mut 0, false);
        assert_eq!(take_buffer_calls(), [BufferCall::Publish]);
        assert_eq!(publishes(false), 1);
    }

    #[test]
    fn modified_sequence_increments() {
        let ctx = make_ctx();
        assert_eq!(ctx.get_modified_sequence(), 0);
        assert_eq!(ctx.get_modified_sequence(), 1);
        assert_eq!(ctx.get_modified_sequence(), 2);
    }

    #[test]
    fn timestamp_starts_near_zero() {
        let ctx = make_ctx();
        let ts = ctx.get_timestamp();
        // Allow a small window (within 100ms worth of ticks).
        assert!(ts < 61_440_000, "timestamp {ts} too large");
    }

    // -- Process registration --

    #[test]
    fn register_and_unregister_process() {
        let ctx = make_ctx();

        assert!(!ctx.is_process_registered(1));
        ctx.register_process(
            1,
            Box::new(crate::memory::physical_memory::tests_helper::DummyCpuMemory),
        );
        assert!(ctx.is_process_registered(1));

        ctx.unregister_process(1);
        assert!(!ctx.is_process_registered(1));
    }

    #[test]
    fn create_memory_manager_for_registered_process() {
        let ctx = make_ctx();
        ctx.register_process(
            7,
            Box::new(crate::memory::physical_memory::tests_helper::DummyCpuMemory),
        );

        // A memory manager can now be created and used to translate addresses
        // (an unmapped GPU VA reports as unmapped rather than panicking).
        let mm = ctx.create_memory_manager(7, 4 * 1024 * 1024 * 1024);
        assert!(!mm.is_mapped(0x1000));

        // The registry still holds its own reference (the Arc is shared).
        assert!(ctx.is_process_registered(7));
    }

    #[test]
    #[should_panic(expected = "is not registered")]
    fn create_memory_manager_for_unregistered_process_panics() {
        let ctx = make_ctx();
        let _ = ctx.create_memory_manager(99, 0);
    }

    #[test]
    #[should_panic(expected = "already registered")]
    fn register_process_duplicate_panics() {
        let ctx = make_ctx();
        ctx.register_process(
            1,
            Box::new(crate::memory::physical_memory::tests_helper::DummyCpuMemory),
        );
        ctx.register_process(
            1,
            Box::new(crate::memory::physical_memory::tests_helper::DummyCpuMemory),
        );
    }

    // -- Deferred actions --

    #[test]
    fn deferred_actions_run_in_order() {
        let ctx = make_ctx();
        let log = std::sync::Arc::new(Mutex::new(Vec::new()));

        let log1 = log.clone();
        ctx.enqueue_deferred_action(Box::new(move || {
            log1.lock().push(1);
        }));
        let log2 = log.clone();
        ctx.enqueue_deferred_action(Box::new(move || {
            log2.lock().push(2);
        }));

        assert!(ctx.run_deferred_actions());
        assert_eq!(*log.lock(), [1, 2]);
    }

    #[test]
    fn deferred_actions_empty_is_noop() {
        let ctx = make_ctx();
        assert!(!ctx.run_deferred_actions());
    }

    // -- Sync actions --

    struct TestSyncAction {
        pre_called: std::sync::Arc<std::sync::atomic::AtomicBool>,
        post_called: std::sync::Arc<std::sync::atomic::AtomicBool>,
    }

    impl SyncActionHandler for TestSyncAction {
        fn sync_pre_action(&mut self, _syncpoint: bool) -> bool {
            self.pre_called
                .store(true, std::sync::atomic::Ordering::SeqCst);
            false // keep in list
        }
        fn sync_action(&mut self, _syncpoint: bool) -> bool {
            self.post_called
                .store(true, std::sync::atomic::Ordering::SeqCst);
            true // remove from list
        }
    }

    #[test]
    fn create_host_sync_runs_actions() {
        let ctx = make_ctx();

        let pre = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
        let post = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));

        ctx.register_sync_action(
            Box::new(TestSyncAction {
                pre_called: pre.clone(),
                post_called: post.clone(),
            }),
            false,
        );

        ctx.create_host_sync_if_needed(HostSyncFlags::FORCE);

        assert!(pre.load(std::sync::atomic::Ordering::SeqCst));
        assert!(post.load(std::sync::atomic::Ordering::SeqCst));
        assert_eq!(ctx.sync_number(), 1);

        let syncs = ctx.renderer.syncs_created.lock();
        assert_eq!(syncs.len(), 1);
        assert_eq!(syncs[0], (0, false));
    }

    #[test]
    fn create_host_sync_runs_all_pre_actions_before_prefers_strict_sync() {
        struct OrderAction {
            id: usize,
            strict: bool,
            events: std::sync::Arc<parking_lot::Mutex<Vec<(&'static str, usize)>>>,
        }

        impl SyncActionHandler for OrderAction {
            fn sync_pre_action(&mut self, _syncpoint: bool) -> bool {
                self.events.lock().push(("pre", self.id));
                false
            }
            fn prefers_strict_sync(&self) -> bool {
                self.events.lock().push(("strict", self.id));
                self.strict
            }
            fn sync_action(&mut self, _syncpoint: bool) -> bool {
                self.events.lock().push(("post", self.id));
                true
            }
        }

        let ctx = make_ctx();
        let events = std::sync::Arc::new(parking_lot::Mutex::new(Vec::new()));
        ctx.register_sync_action(
            Box::new(OrderAction {
                id: 0,
                strict: true,
                events: std::sync::Arc::clone(&events),
            }),
            false,
        );
        ctx.register_sync_action(
            Box::new(OrderAction {
                id: 1,
                strict: true,
                events: std::sync::Arc::clone(&events),
            }),
            false,
        );

        ctx.create_host_sync_if_needed(HostSyncFlags::empty());

        assert_eq!(
            *events.lock(),
            [
                ("pre", 0),
                ("pre", 1),
                ("strict", 0),
                ("post", 0),
                ("post", 1),
            ]
        );
        assert_eq!(*ctx.renderer.syncs_created.lock(), [(0, true)]);
    }

    #[test]
    fn action_registered_during_host_sync_runs_on_the_next_one() {
        /// Registers `next` when it runs.
        struct RegisteringAction {
            ctx: std::sync::Weak<GpuContext<MockRenderer>>,
            next: Option<TestSyncAction>,
        }

        impl SyncActionHandler for RegisteringAction {
            fn sync_pre_action(&mut self, _syncpoint: bool) -> bool {
                false
            }
            fn sync_action(&mut self, _syncpoint: bool) -> bool {
                let ctx = self.ctx.upgrade().unwrap();
                ctx.register_sync_action(Box::new(self.next.take().unwrap()), false);
                true
            }
        }

        let ctx = std::sync::Arc::new(make_ctx());
        let pre = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
        let post = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
        ctx.register_sync_action(
            Box::new(RegisteringAction {
                ctx: std::sync::Arc::downgrade(&ctx),
                next: Some(TestSyncAction {
                    pre_called: pre,
                    post_called: post.clone(),
                }),
            }),
            true,
        );

        ctx.create_host_sync_if_needed(HostSyncFlags::SYNCPOINT);
        assert!(!post.load(std::sync::atomic::Ordering::SeqCst));

        // Nothing but the registration itself asks for this sync.
        ctx.create_host_sync_if_needed(HostSyncFlags::empty());
        assert!(post.load(std::sync::atomic::Ordering::SeqCst));
        assert_eq!(ctx.sync_number(), 2);
    }

    #[test]
    fn no_sync_created_when_not_needed() {
        let ctx = make_ctx();
        ctx.create_host_sync_if_needed(HostSyncFlags::empty());
        assert_eq!(ctx.sync_number(), 0);
        assert!(ctx.renderer.syncs_created.lock().is_empty());
    }

    // -- Global-BDA write epochs --

    #[test]
    fn bda_write_epoch_at_sync_is_the_one_it_was_sealed_with() {
        let ctx = make_ctx();
        ctx.bump_bda_write_epoch();
        assert_eq!(ctx.bda_write_epoch_at_sync(0), None, "not sealed yet");
        ctx.create_host_sync_if_needed(HostSyncFlags::FORCE);

        // Writes of later submissions.
        ctx.bump_bda_write_epoch();
        ctx.bump_bda_write_epoch();
        assert_eq!(ctx.bda_write_epoch(), 3);
        assert_eq!(ctx.last_bda_write_sync(), 1);
        assert_eq!(ctx.bda_write_epoch_at_sync(0), Some(1));
        assert_eq!(ctx.bda_write_epoch_at_sync(1), None);

        ctx.create_host_sync_if_needed(HostSyncFlags::FORCE);
        assert_eq!(ctx.bda_write_epoch_at_sync(0), Some(1));
        assert_eq!(ctx.bda_write_epoch_at_sync(1), Some(3));
        assert_eq!(ctx.sync_number(), 2);
        assert_eq!(ctx.last_bda_write_sync(), 1, "nobody wrote since");

        for sync_number in 2..=BDA_EPOCH_RING_LEN as u64 {
            ctx.record_bda_epoch_at_sync(sync_number);
        }
        assert_eq!(ctx.bda_write_epoch_at_sync(0), None, "too long ago");
        assert_eq!(ctx.bda_write_epoch_at_sync(1), Some(3));
    }

    #[test]
    fn bda_writers_do_not_have_buffers_looked_at_again() {
        let ctx = make_ctx();
        let generation = ctx.buffer_generation();
        let gpu_write_epoch = ctx.gpu_write_epoch();

        assert_eq!(ctx.bda_write_epoch(), 0);
        assert_eq!(ctx.bump_bda_write_epoch(), 1);
        assert_eq!(ctx.bump_bda_write_epoch(), 2);
        assert_eq!(ctx.bda_write_epoch(), 2);
        assert_eq!(ctx.gpu_write_epoch(), gpu_write_epoch + 2);
        assert_eq!(ctx.buffer_generation(), generation);
    }

    // -- Synchronization sharing (Step 0.3) --

    #[test]
    fn synchronization_arc_shares_counters() {
        let ctx = make_ctx();
        let shared = ctx.synchronization_arc();

        // An increment through the context is visible through the shared Arc
        // (the HLE `GpuBackedSyncpoints` adapter wraps exactly this handle).
        ctx.synchronization().increment_syncpoint(7);
        assert_eq!(shared.get_syncpoint_value(7), 1);

        // And vice versa: an increment through the shared handle is visible
        // through the context accessor.
        shared.increment_syncpoint(7);
        assert_eq!(ctx.synchronization().get_syncpoint_value(7), 2);
    }

    // -- Thread management --

    #[test]
    fn gpu_thread_detection() {
        let ctx = make_ctx();
        assert!(!ctx.is_gpu_thread());
        ctx.set_gpu_thread();
        assert!(ctx.is_gpu_thread());
    }

    #[test]
    fn capabilities_available_after_set_gpu_thread() {
        let ctx = make_ctx();
        ctx.set_gpu_thread();
        let caps = ctx.capabilities();
        assert_eq!(caps.api, TargetApi::OpenGl);
    }

    #[test]
    fn compute_4k_target_scale_maps_standard_resolutions_without_overscaling() {
        assert!(
            (GpuContext::<MockRenderer>::compute_4k_target_scale(3840, 2160, 3840, 2160) - 1.0)
                .abs()
                < 1e-4
        );
        assert!(
            (GpuContext::<MockRenderer>::compute_4k_target_scale(2880, 1620, 3840, 2160)
                - (4.0 / 3.0))
                .abs()
                < 1e-4
        );
        assert!(
            (GpuContext::<MockRenderer>::compute_4k_target_scale(2560, 1440, 3840, 2160) - 1.5)
                .abs()
                < 1e-4
        );
        assert!(
            (GpuContext::<MockRenderer>::compute_4k_target_scale(1920, 1080, 3840, 2160) - 2.0)
                .abs()
                < 1e-4
        );
        assert!(
            (GpuContext::<MockRenderer>::compute_4k_target_scale(1600, 900, 1920, 1080) - 2.4)
                .abs()
                < 1e-4
        );
        assert!(
            (GpuContext::<MockRenderer>::compute_4k_target_scale(1280, 720, 1920, 1080) - 3.0)
                .abs()
                < 1e-4
        );
        // Clamped so a 3840x2160 backing surface with a 1280x720 crop never exceeds 8192x4608.
        let clamped = GpuContext::<MockRenderer>::compute_4k_target_scale(1280, 720, 3840, 2160);
        assert!(clamped <= (8192.0 / 3840.0) + 1e-4);
        assert!(clamped >= 2.0);
    }

    #[test]
    fn auto_perf_controller_steps_down_and_recovers_with_hysteresis() {
        let mut ctrl = AutoPerfController::new();
        let mut scale = 1.0f32;

        // 24 consecutive slow frames at 60 Hz target (16.67ms) step scale down from 1.0 -> 0.75.
        let mut stepped = None;
        for _ in 0..30 {
            if let Some(next) = ctrl.on_frame_sample(28.0, 60, 1.0, scale, 1500, 4000, 0, false) {
                stepped = Some(next);
                scale = next;
                break;
            }
        }
        assert_eq!(stepped, Some(0.75));

        // Cooldown prevents immediate thrashing even if still slow.
        for _ in 0..40 {
            assert_eq!(
                ctrl.on_frame_sample(16.0, 60, 1.0, scale, 1500, 4000, 0, false),
                None
            );
        }

        // Sustained locked-60 Hz frames (~16.7ms) with low VRAM pressure step cleanly back up to ceiling 1.0.
        let mut recovered = None;
        for _ in 0..140 {
            if let Some(next) = ctrl.on_frame_sample(16.7, 60, 1.0, scale, 1500, 4000, 0, false) {
                recovered = Some(next);
                break;
            }
        }
        assert_eq!(recovered, Some(1.0));
    }

    #[test]
    fn auto_perf_controller_restores_scale_on_frame_capped_title() {
        let mut ctrl = AutoPerfController::new();
        let mut scale = 1.0f32;
        // 30 FPS-capped game (33.3ms) with 60 Hz target steps down once...
        for _ in 0..30 {
            if let Some(next) = ctrl.on_frame_sample(33.3, 60, 1.0, scale, 1200, 4000, 0, false) {
                scale = next;
                break;
            }
        }
        assert_eq!(scale, 0.75);
        // ...still locked at 33.3ms (<5% EMA gain) -> detects frame cap, restores 1.0, and backs off!
        let mut restored = None;
        for _ in 0..100 {
            if let Some(next) = ctrl.on_frame_sample(33.3, 60, 1.0, scale, 1200, 4000, 0, false) {
                restored = Some(next);
                scale = next;
                break;
            }
        }
        assert_eq!(restored, Some(1.0));
        // During backoff, stays at 1.0 instead of cascading to 0.5x.
        for _ in 0..100 {
            assert_eq!(
                ctrl.on_frame_sample(33.3, 60, 1.0, scale, 1200, 4000, 0, false),
                None
            );
        }
    }

    #[test]
    fn auto_perf_controller_ignores_pso_spikes_and_reacts_to_vram_pressure() {
        let mut ctrl = AutoPerfController::new();
        // Foreground PSO compile spikes must never trigger a false downscale.
        for _ in 0..40 {
            assert_eq!(
                ctrl.on_frame_sample(95.0, 60, 1.0, 1.0, 1000, 4000, 0, true),
                None
            );
        }
        // Sustained VRAM pressure (90%) steps down cleanly even if frame time is okay.
        let mut stepped = None;
        for _ in 0..20 {
            if let Some(next) = ctrl.on_frame_sample(14.0, 60, 1.0, 1.0, 3600, 4000, 0, false) {
                stepped = Some(next);
                break;
            }
        }
        assert_eq!(stepped, Some(0.75));
    }

    #[test]
    fn auto_perf_controller_reacts_to_vram_pressure_earlier_on_small_cards() {
        let steps_down_at = |cur_scale: f32, used_mib: u64, budget_mib: u64| {
            let mut ctrl = AutoPerfController::new();
            (0..60).any(|_| {
                ctrl.on_frame_sample(16.0, 60, 1.0, cur_scale, used_mib, budget_mib, 0, false)
                    .is_some()
            })
        };
        assert!(!steps_down_at(1.0, 3358, 4096), "just under 82% at 1.0x");
        assert!(steps_down_at(1.0, 3359, 4096), "82% at 1.0x");
        assert!(steps_down_at(1.0, 3779, 4608));
        assert!(
            !steps_down_at(0.75, 3481, 4096),
            "85% at 0.75x must not push small cards down to 0.5x"
        );
        assert!(steps_down_at(0.75, 3605, 4096), "88% at 0.75x");
        assert!(!steps_down_at(1.0, 4055, 4609), "just under 88%");
        assert!(steps_down_at(1.0, 4056, 4609), "88%");
    }

    #[test]
    fn auto_perf_controller_keeps_vram_step_down_when_cpu_bound() {
        let mut ctrl = AutoPerfController::new();
        // CPU-bound at 28 ms, so no scale ever changes the frame time.
        let mut frames = 0;
        let mut scale = 1.0f32;
        while scale > 0.9 && frames < 24 {
            frames += 1;
            if let Some(next) = ctrl.on_frame_sample(28.0, 60, 1.0, scale, 3440, 4096, 0, false) {
                scale = next;
            }
        }
        assert_eq!(scale, 0.75);
        assert_eq!(
            frames,
            AutoPerfController::VRAM_STEP_DOWN_FRAMES,
            "VRAM pressure (84%) triggers before the frame time does"
        );

        // The smaller render targets bring usage down to 78%. Frame time alone may try
        // 0.5x, but giving that up again must not lead back to 1.0x.
        for frame in 0..5_000 {
            if let Some(next) = ctrl.on_frame_sample(28.0, 60, 1.0, scale, 3195, 4096, 0, false) {
                scale = next;
            }
            assert!(scale <= 0.75, "reverted to {scale}x in frame {frame}");
        }
    }

    #[test]
    fn auto_perf_controller_does_not_restore_scale_under_vram_pressure() {
        let mut ctrl = AutoPerfController::new();
        let mut scale = 0.75f32;
        for _ in 0..30 {
            if let Some(next) = ctrl.on_frame_sample(28.0, 60, 1.0, scale, 1500, 4096, 0, false) {
                scale = next;
                break;
            }
        }
        assert_eq!(scale, 0.5, "stepped down because of the frame time");

        // It did not help, but VRAM has filled up in the meantime.
        for _ in 0..200 {
            assert_eq!(
                ctrl.on_frame_sample(28.0, 60, 1.0, scale, 3440, 4096, 0, false),
                None
            );
        }
        assert!(ctrl.cap_backoff_frames > 0, "recognized as CPU-bound");
    }

    #[test]
    fn shader_cache_cancel_flips_token_and_dispose_does_not_deadlock_during_init() {
        let ctx = Arc::new(make_ctx());
        ctx.set_gpu_thread();
        ctx.register_process(
            1,
            Box::new(crate::memory::physical_memory::tests_helper::DummyCpuMemory),
        );
        let phys = ctx.physical_memory(1).expect("registered physical memory");

        let cancel = ctx.shader_cache_cancel();
        assert!(!cancel.load(Ordering::Acquire));

        let caches = ctx.get_or_create_process_caches(&phys, || {
            let (buf_renderer, buf_phys, buf_ctx) =
                crate::memory::buffer::tests_support::make_test_deps(0x10000);
            let buffer_cache = BufferCache::new(buf_renderer, buf_phys, buf_ctx);
            let texture_cache = ctx.get_or_create_texture_cache(&phys);
            let shader_cache = ShaderCache::new(Arc::clone(&ctx), ctx.renderer_arc());
            ProcessGpuCaches::new(
                Arc::new(Mutex::new(buffer_cache)),
                texture_cache,
                Arc::new(Mutex::new(shader_cache)),
            )
        });

        // Simulate `shader_cache.initialize(cancel)` running outside `process_caches.lock()`
        // while `dispose()` runs concurrently on another thread.
        let entered = Arc::new((Mutex::new(false), parking_lot::Condvar::new()));
        let worker_caches = Arc::clone(&caches);
        let worker_cancel = Arc::clone(&cancel);
        let worker_entered = Arc::clone(&entered);
        let init_thread = thread::spawn(move || {
            let _sc_guard = worker_caches.shader_cache.lock();
            {
                let mut flag = worker_entered.0.lock();
                *flag = true;
                drop(flag);
                worker_entered.1.notify_all();
            }
            let deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
            while !worker_cancel.load(Ordering::Acquire) {
                assert!(
                    std::time::Instant::now() < deadline,
                    "cancel token was never flipped by dispose()"
                );
                thread::sleep(std::time::Duration::from_millis(2));
            }
        });

        {
            let mut flag = entered.0.lock();
            while !*flag {
                entered.1.wait(&mut flag);
            }
        }

        // `dispose()` must flip `shader_cache_cancel` and finish without deadlocking
        // on `process_caches` or `shader_cache`.
        let dispose_ctx = Arc::clone(&ctx);
        let (done_tx, done_rx) = std::sync::mpsc::channel();
        let dispose_thread = thread::spawn(move || {
            dispose_ctx.dispose();
            let _ = done_tx.send(());
        });

        done_rx
            .recv_timeout(std::time::Duration::from_secs(5))
            .expect("dispose() deadlocked while shader cache init was active");
        init_thread.join().expect("init thread join");
        dispose_thread.join().expect("dispose thread join");
        assert!(cancel.load(Ordering::Acquire));

        // Repeated calls to `ensure_shader_cache_initialized` after cancel return immediately.
        caches.ensure_shader_cache_initialized(ctx.shader_cache_cancel());
    }

    #[test]
    fn pending_readback_sync_lifecycle_and_clear_on_host_sync() {
        let ctx = make_ctx();
        assert!(!ctx.has_pending_readback_sync());

        ctx.set_pending_readback_sync();
        assert!(ctx.has_pending_readback_sync());

        ctx.clear_pending_readback_sync();
        assert!(!ctx.has_pending_readback_sync());

        ctx.set_pending_readback_sync();
        assert!(ctx.has_pending_readback_sync());
        ctx.create_host_sync_if_needed(HostSyncFlags::NONE);
        assert!(!ctx.has_pending_readback_sync());

        ctx.set_pending_readback_sync();
        ctx.create_host_sync_if_needed(HostSyncFlags::FORCE);
        assert!(!ctx.has_pending_readback_sync());
        assert_eq!(ctx.sync_number(), 1);
    }

    #[test]
    fn gpu_flush_epoch_advances_on_frame_boundaries_and_strict_sync() {
        let ctx = make_ctx();
        let e0 = ctx.gpu_flush_epoch();
        assert_eq!(e0, 1);

        // Non-strict sync does not advance the flush epoch.
        ctx.create_host_sync_if_needed(HostSyncFlags::FORCE);
        assert_eq!(ctx.gpu_flush_epoch(), e0);

        // Strict sync submits/flushes the command buffer and advances the epoch.
        ctx.create_host_sync_if_needed(HostSyncFlags::FORCE | HostSyncFlags::STRICT);
        let e1 = ctx.gpu_flush_epoch();
        assert_eq!(e1, e0 + 1);

        // Frame boundary helpers and explicit advance each bump the epoch.
        ctx.advance_sequence_for_frame();
        assert_eq!(ctx.gpu_flush_epoch(), e1 + 1);
        let _ = ctx.advance_frame();
        assert_eq!(ctx.gpu_flush_epoch(), e1 + 2);
        ctx.advance_gpu_flush_epoch();
        assert_eq!(ctx.gpu_flush_epoch(), e1 + 3);
    }
}
