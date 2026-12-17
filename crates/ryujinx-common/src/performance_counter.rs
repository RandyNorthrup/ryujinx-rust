// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! High-resolution performance counter.
//!
//! Provides monotonically increasing timestamps with nanosecond precision,
//! equivalent to C# `Ryujinx.Common.PerformanceCounter` backed by
//! `System.Diagnostics.Stopwatch`.

use std::sync::atomic::{AtomicU32, AtomicU64, Ordering};
use std::time::Instant;

/// Lazily initialized epoch for relative timestamps.
static EPOCH: std::sync::OnceLock<Instant> = std::sync::OnceLock::new();

/// Switch ARM generic timer frequency (`CNTFRQ_EL0` = 19.2 MHz).
const SWITCH_CNTFRQ_HZ: u128 = 19_200_000;

/// Sentinel stored in [`JIT_PAUSE_START_NS`] when no foreground JIT compile is active.
const NOT_PAUSED: u64 = u64::MAX;

/// Number of guest threads currently inside foreground Tier-0 JIT compilation.
static ACTIVE_JIT_COMPILES: AtomicU32 = AtomicU32::new(0);

/// Monotonic count of foreground Tier-0 JIT compilations started or completed.
static JIT_COMPILE_COUNT: AtomicU64 = AtomicU64::new(0);

/// Cumulative host nanoseconds spent inside foreground Tier-0 JIT compilation.
static JIT_COMPILE_TOTAL_NS: AtomicU64 = AtomicU64::new(0);

/// Timestamp (nanoseconds since [`EPOCH`]) when the most recent foreground
/// Tier-0 JIT compile completed (`0` if none has completed yet).
static LAST_JIT_COMPILE_NS: AtomicU64 = AtomicU64::new(0);

/// Seqlock generation protecting [`JIT_PAUSED_TOTAL_NS`] and [`JIT_PAUSE_START_NS`]
/// (odd while a `0 -> 1` or `1 -> 0` pause transition is being committed).
static JIT_CLOCK_SEQ: AtomicU64 = AtomicU64::new(0);

/// Cumulative wall-clock nanoseconds spent with at least one foreground Tier-0
/// JIT compile active (union across concurrent compiles; never double-counted).
static JIT_PAUSED_TOTAL_NS: AtomicU64 = AtomicU64::new(0);

/// Wall-clock timestamp when [`ACTIVE_JIT_COMPILES`] transitioned `0 -> 1`, or
/// [`NOT_PAUSED`] when no foreground JIT compile is active.
static JIT_PAUSE_START_NS: AtomicU64 = AtomicU64::new(NOT_PAUSED);

/// Serializes `0 -> 1` and `1 -> 0` pause transitions and speed-multiplier
/// changes on the guest virtual clock.
static JIT_CLOCK_LOCK: std::sync::Mutex<u32> = std::sync::Mutex::new(0);

/// Guest clock speed multiplier encoded in thousandths (`1000` = `1.000x`,
/// clamped to `250..=4000` = `0.25x..=4.00x`). Protected for writes by
/// [`JIT_CLOCK_LOCK`] + [`JIT_CLOCK_SEQ`].
static SPEED_MULT_X1000: AtomicU32 = AtomicU32::new(1000);

/// Unscaled JIT-free guest nanoseconds at the last speed-multiplier transition.
static SPEED_BASE_RAW_NS: AtomicU64 = AtomicU64::new(0);

/// Scaled virtual guest nanoseconds at the last speed-multiplier transition.
static SPEED_BASE_SCALED_NS: AtomicU64 = AtomicU64::new(0);

/// Lock-free RAII guard tracking an active foreground Tier-0 JIT compilation.
///
/// Pauses the virtual guest clock ([`PerformanceCounter::guest_elapsed_nanoseconds`])
/// across foreground code generation so guest timers (`KTimeManager`), `CNTPCT_EL0`,
/// `audren` ticks, and `VSync` pacing do not run ahead while a guest CPU core is
/// momentarily stalled inside host JIT compilation.
#[derive(Debug)]
pub struct JitCompileGuard {
    start_ns: u64,
}

impl Drop for JitCompileGuard {
    fn drop(&mut self) {
        let now = PerformanceCounter::elapsed_nanoseconds();
        let dur = now.saturating_sub(self.start_ns);
        JIT_COMPILE_TOTAL_NS.fetch_add(dur, Ordering::Relaxed);
        LAST_JIT_COMPILE_NS.store(now, Ordering::Release);
        JIT_COMPILE_COUNT.fetch_add(1, Ordering::Release);
        let mut active = JIT_CLOCK_LOCK
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        *active = active.saturating_sub(1);
        if *active == 0 {
            JIT_CLOCK_SEQ.fetch_add(1, Ordering::AcqRel);
            let pause_end = PerformanceCounter::elapsed_nanoseconds();
            let pause_start = JIT_PAUSE_START_NS.swap(NOT_PAUSED, Ordering::Release);
            if pause_start != NOT_PAUSED {
                JIT_PAUSED_TOTAL_NS
                    .fetch_add(pause_end.saturating_sub(pause_start), Ordering::Release);
            }
            JIT_CLOCK_SEQ.fetch_add(1, Ordering::Release);
        }
        ACTIVE_JIT_COMPILES.store(*active, Ordering::Release);
    }
}

fn epoch() -> Instant {
    *EPOCH.get_or_init(Instant::now)
}

/// High-resolution performance counter.
///
/// All methods return durations relative to an epoch established at first use.
pub struct PerformanceCounter;

impl PerformanceCounter {
    /// Number of nanoseconds in one millisecond.
    pub const NANOS_PER_MILLISECOND: u64 = 1_000_000;

    /// Number of nanoseconds in one second.
    pub const NANOS_PER_SECOND: u64 = 1_000_000_000;

    /// Number of nanoseconds in one minute.
    pub const NANOS_PER_MINUTE: u64 = Self::NANOS_PER_SECOND * 60;

    /// Number of nanoseconds in one hour.
    pub const NANOS_PER_HOUR: u64 = Self::NANOS_PER_MINUTE * 60;

    /// Number of nanoseconds in one day.
    pub const NANOS_PER_DAY: u64 = Self::NANOS_PER_HOUR * 24;

    /// Nanoseconds elapsed since the counter epoch.
    ///
    /// # Panics
    ///
    /// Panics if the elapsed time exceeds `u64::MAX` nanoseconds (~584 years).
    #[must_use]
    #[allow(clippy::cast_possible_truncation)]
    pub fn elapsed_nanoseconds() -> u64 {
        epoch().elapsed().as_nanos() as u64
    }

    /// Milliseconds elapsed since the counter epoch.
    ///
    /// # Panics
    ///
    /// Panics if the elapsed time exceeds `u64::MAX` milliseconds.
    #[must_use]
    #[allow(clippy::cast_possible_truncation)]
    pub fn elapsed_milliseconds() -> u64 {
        epoch().elapsed().as_millis() as u64
    }

    /// Microseconds elapsed since the counter epoch.
    ///
    /// # Panics
    ///
    /// Panics if the elapsed time exceeds `u64::MAX` microseconds.
    #[must_use]
    #[allow(clippy::cast_possible_truncation)]
    pub fn elapsed_microseconds() -> u64 {
        epoch().elapsed().as_micros() as u64
    }

    /// Strictly monotonic guest-virtual nanoseconds since the counter epoch,
    /// pausing whenever any guest thread is executing foreground Tier-0 JIT
    /// compilation and advancing 1:1 with host wall time otherwise.
    ///
    /// Lock-free on the hot path (seqlock over two atomics); eliminates
    /// cross-thread cold-JIT timer skew where `KTimeManager` timeouts,
    /// `CNTPCT_EL0`, `audren` ticks, or `VSync` fire prematurely while a guest
    /// core is stalled inside Cranelift codegen.
    #[must_use]
    pub fn guest_elapsed_nanoseconds() -> u64 {
        loop {
            let seq1 = JIT_CLOCK_SEQ.load(Ordering::Acquire);
            if (seq1 & 1) != 0 {
                std::hint::spin_loop();
                continue;
            }
            let paused_total = JIT_PAUSED_TOTAL_NS.load(Ordering::Acquire);
            let pause_start = JIT_PAUSE_START_NS.load(Ordering::Acquire);
            let mult_x1000 = SPEED_MULT_X1000.load(Ordering::Acquire);
            let base_raw = SPEED_BASE_RAW_NS.load(Ordering::Acquire);
            let base_scaled = SPEED_BASE_SCALED_NS.load(Ordering::Acquire);
            let now = Self::elapsed_nanoseconds();
            let seq2 = JIT_CLOCK_SEQ.load(Ordering::Acquire);
            if seq1 == seq2 {
                let effective_now = if pause_start == NOT_PAUSED {
                    now
                } else {
                    pause_start.min(now)
                };
                let raw_guest_ns = effective_now.saturating_sub(paused_total);
                if mult_x1000 == 1000 && base_raw == 0 && base_scaled == 0 {
                    return raw_guest_ns;
                }
                let delta = raw_guest_ns.saturating_sub(base_raw);
                let scaled_delta = if mult_x1000 == 1000 {
                    delta
                } else {
                    u64::try_from(u128::from(delta).saturating_mul(u128::from(mult_x1000)) / 1000)
                        .unwrap_or(u64::MAX)
                };
                return base_scaled.saturating_add(scaled_delta);
            }
        }
    }

    /// Sets the live CPU tick-rate speed multiplier (`0.25..=4.0`, default
    /// `1.0`) for true Turbo Mode / Slow-Motion across `CNTPCT_EL0`,
    /// `svcGetSystemTick`, `KTimeManager`, and `VSync` pacing.
    ///
    /// Strictly monotonic across arbitrary live transitions; no-op fast path
    /// when the rounded multiplier is unchanged.
    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
    pub fn set_speed_multiplier(multiplier: f32) {
        let clamped = if multiplier.is_finite() {
            multiplier.clamp(0.25, 4.0)
        } else {
            1.0
        };
        let new_mult_x1000 = ((clamped * 1000.0).round() as u32).clamp(250, 4000);
        if SPEED_MULT_X1000.load(Ordering::Acquire) == new_mult_x1000 {
            return;
        }
        let _active = JIT_CLOCK_LOCK
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let old_mult_x1000 = SPEED_MULT_X1000.load(Ordering::Relaxed);
        if old_mult_x1000 == new_mult_x1000 {
            return;
        }
        JIT_CLOCK_SEQ.fetch_add(1, Ordering::AcqRel);
        let paused_total = JIT_PAUSED_TOTAL_NS.load(Ordering::Relaxed);
        let pause_start = JIT_PAUSE_START_NS.load(Ordering::Relaxed);
        let now = Self::elapsed_nanoseconds();
        let effective_now = if pause_start == NOT_PAUSED {
            now
        } else {
            pause_start.min(now)
        };
        let raw_guest_ns = effective_now.saturating_sub(paused_total);
        let old_base_raw = SPEED_BASE_RAW_NS.load(Ordering::Relaxed);
        let old_base_scaled = SPEED_BASE_SCALED_NS.load(Ordering::Relaxed);
        let delta = raw_guest_ns.saturating_sub(old_base_raw);
        let scaled_delta = if old_mult_x1000 == 1000 {
            delta
        } else {
            u64::try_from(u128::from(delta).saturating_mul(u128::from(old_mult_x1000)) / 1000)
                .unwrap_or(u64::MAX)
        };
        let current_scaled = old_base_scaled.saturating_add(scaled_delta);
        SPEED_BASE_RAW_NS.store(raw_guest_ns, Ordering::Release);
        SPEED_BASE_SCALED_NS.store(current_scaled, Ordering::Release);
        SPEED_MULT_X1000.store(new_mult_x1000, Ordering::Release);
        JIT_CLOCK_SEQ.fetch_add(1, Ordering::Release);
    }

    /// Returns the active CPU tick-rate speed multiplier (`0.25..=4.0`).
    #[must_use]
    #[allow(clippy::cast_precision_loss)]
    pub fn speed_multiplier() -> f32 {
        SPEED_MULT_X1000.load(Ordering::Acquire) as f32 / 1000.0
    }

    /// Returns the active CPU tick-rate speed multiplier in thousandths (`1000` = `1.0x`).
    #[must_use]
    pub fn speed_multiplier_x1000() -> u32 {
        SPEED_MULT_X1000.load(Ordering::Acquire)
    }

    /// Unified monotonic 19.2 MHz Switch system counter shared by both
    /// `MRS CNTPCT_EL0`/`CNTVCT_EL0` and `svcGetSystemTick`.
    #[must_use]
    pub fn guest_system_tick() -> u64 {
        let ns = u128::from(Self::guest_elapsed_nanoseconds());
        u64::try_from(ns.saturating_mul(SWITCH_CNTFRQ_HZ) / u128::from(Self::NANOS_PER_SECOND))
            .unwrap_or(u64::MAX)
    }

    /// Mark the calling thread as executing foreground Tier-0 JIT compilation.
    #[must_use]
    pub fn enter_jit_compile() -> JitCompileGuard {
        let start_ns = Self::elapsed_nanoseconds();
        {
            let mut active = JIT_CLOCK_LOCK
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            if *active == 0 {
                JIT_CLOCK_SEQ.fetch_add(1, Ordering::AcqRel);
                let pause_at = Self::elapsed_nanoseconds();
                JIT_PAUSE_START_NS.store(pause_at, Ordering::Release);
                JIT_CLOCK_SEQ.fetch_add(1, Ordering::Release);
            }
            *active += 1;
            ACTIVE_JIT_COMPILES.store(*active, Ordering::Release);
        }
        JIT_COMPILE_COUNT.fetch_add(1, Ordering::Relaxed);
        JitCompileGuard { start_ns }
    }

    /// Number of guest threads currently executing foreground Tier-0 JIT
    /// compilation.
    #[must_use]
    pub fn active_jit_compiles() -> u32 {
        ACTIVE_JIT_COMPILES.load(Ordering::Acquire)
    }

    /// Monotonic counter incremented whenever a foreground Tier-0 JIT
    /// compilation starts or finishes.
    #[must_use]
    pub fn jit_compile_count() -> u64 {
        JIT_COMPILE_COUNT.load(Ordering::Acquire)
    }

    /// Cumulative host nanoseconds spent inside completed foreground Tier-0 JIT
    /// compilations since process startup.
    #[must_use]
    pub fn jit_compile_total_ns() -> u64 {
        JIT_COMPILE_TOTAL_NS.load(Ordering::Acquire)
    }

    /// Returns `true` while any guest thread is compiling a foreground Tier-0
    /// JIT unit or completed one within `quiesce_ns` nanoseconds.
    #[must_use]
    pub fn is_jit_compile_burst_active(quiesce_ns: u64) -> bool {
        if ACTIVE_JIT_COMPILES.load(Ordering::Acquire) > 0 {
            return true;
        }
        let last = LAST_JIT_COMPILE_NS.load(Ordering::Acquire);
        if last == 0 {
            return false;
        }
        Self::elapsed_nanoseconds().saturating_sub(last) < quiesce_ns
    }

    /// Restart the epoch to "now".
    ///
    /// This is equivalent to `Logger.RestartTime()` in the C# codebase.
    /// Note: this only works before the first call to any `elapsed_*` method.
    /// After the `OnceLock` is initialized, calling this is a no-op.
    pub fn restart() {
        // Re-initialize the epoch.  Since `OnceLock` doesn't support reset,
        // callers should be aware this only works on the first call.
        let _ = EPOCH.set(Instant::now());
    }
}

/// Optional zero-overhead runtime performance profiler (`RYUJINX_PERF_PROFILE=1`).
///
/// All call sites short-circuit on a cached `OnceLock<bool>` when unset.
pub mod perf_prof {
    use std::sync::OnceLock;
    use std::sync::atomic::{AtomicU64, Ordering};

    static ENABLED: OnceLock<bool> = OnceLock::new();

    /// Snapshot of cumulative nanosecond & count profiler counters.
    #[derive(Debug, Default, Clone, Copy)]
    pub struct PerfSnapshot {
        /// Maxwell -> SPIR-V shader translation time (ns).
        pub shader_translate_ns: u64,
        /// Number of shaders translated on cache miss.
        pub shader_translate_cnt: u64,
        /// Host `create_program` (`vkCreateShaderModule`) time (ns).
        pub shader_create_prog_ns: u64,
        /// Vulkan graphics pipeline / GPL library compilation time (ns).
        pub vk_pso_compile_ns: u64,
        /// Number of Vulkan graphics pipelines / GPL libraries compiled.
        pub vk_pso_compile_cnt: u64,
        /// Total Vulkan graphics draws recorded.
        pub vk_draw_calls: u64,
        /// Total time spent inside `execute_draw` (ns).
        pub vk_draw_ns: u64,
        /// Time spent inside `resolve_buffers_for_draw` (ns).
        pub vk_resolve_buf_ns: u64,
        /// Time spent inside `bind_descriptor_sets` (ns).
        pub vk_bind_desc_ns: u64,
        /// Number of fresh Vulkan descriptor sets allocated (cache misses).
        pub vk_desc_allocs: u64,
        /// Time spent in `vkQueueSubmit` (ns).
        pub vk_submit_ns: u64,
        /// Number of `vkQueueSubmit` calls.
        pub vk_submit_cnt: u64,
        /// Time spent blocking in `vkWaitForFences` (ns).
        pub vk_wait_fence_ns: u64,
        /// Number of blocking `vkWaitForFences` calls.
        pub vk_wait_fence_cnt: u64,
        /// Time spent in `GPU.MainThread` `dispatch_calls` (ns).
        pub gpu_dispatch_ns: u64,
        /// Time spent in `GPU.MainThread` `wait_for_commands` (ns).
        pub gpu_wait_fifo_ns: u64,
        /// Time spent in `GPU.MainThread` `present` (ns).
        pub gpu_present_ns: u64,
        /// Background Tier-1 JIT compiles completed.
        pub tier1_cnt: u64,
        /// Cumulative Tier-1 JIT compile time across workers (ns).
        pub tier1_ns: u64,
        /// Time spent in `StateUpdater::run_dirty_groups` (ns).
        pub gpu_state_groups_ns: u64,
        /// Time spent in `StateUpdater::commit_texture_bindings` (ns).
        pub gpu_commit_tex_ns: u64,
        /// Time spent in `BufferManager::commit_graphics_bindings` (ns).
        pub gpu_commit_buf_ns: u64,
        /// Time spent in `constant_buffer_update` + `flush_ubo_dirty` (ns).
        pub gpu_ubo_ns: u64,
        /// Time spent in `execute_macro` (ns).
        pub gpu_macro_ns: u64,
        /// Time spent in subchannel 1 (Compute) (ns).
        pub gpu_sub1_ns: u64,
        /// Time spent in subchannel 2 (I2M) (ns).
        pub gpu_sub2_ns: u64,
        /// Time spent in subchannel 3 (2D) (ns).
        pub gpu_sub3_ns: u64,
        /// Time spent in subchannel 4 (DMA) (ns).
        pub gpu_sub4_ns: u64,
        /// DMA 2D copy count & time (ns).
        pub dma_2d_cnt: u64,
        /// DMA 2D copy time (ns).
        pub dma_2d_ns: u64,
        /// DMA 1D buffer copy count.
        pub dma_1d_copy_cnt: u64,
        /// DMA 1D buffer copy time (ns).
        pub dma_1d_copy_ns: u64,
        /// DMA 1D clear count.
        pub dma_1d_clear_cnt: u64,
        /// DMA 1D clear time (ns).
        pub dma_1d_clear_ns: u64,
        /// DMA 1D GOB swizzle copy count.
        pub dma_1d_gob_cnt: u64,
        /// DMA 1D GOB swizzle copy time (ns).
        pub dma_1d_gob_ns: u64,
        /// Time spent in `Vulkan` `BufferRegistry::set_data` (ns).
        pub vk_buf_set_ns: u64,
        /// Total `BufferRegistry::set_data` calls.
        pub vk_buf_set_cnt: u64,
        /// `BufferRegistry::set_data` calls that took the GPU-ordered update path.
        pub vk_buf_set_gpu_cnt: u64,
        /// Total subchannel-0 (`3D`) register writes.
        pub gpu_sub0_cnt: u64,
        /// Total time spent in `ChannelProcessorContext::write_subchannel(0, ...)` (ns).
        pub gpu_sub0_ns: u64,
    }

    static SHADER_TRANSLATE_NS: AtomicU64 = AtomicU64::new(0);
    static SHADER_TRANSLATE_CNT: AtomicU64 = AtomicU64::new(0);
    static SHADER_CREATE_PROG_NS: AtomicU64 = AtomicU64::new(0);
    static VK_PSO_COMPILE_NS: AtomicU64 = AtomicU64::new(0);
    static VK_PSO_COMPILE_CNT: AtomicU64 = AtomicU64::new(0);
    static VK_DRAW_CALLS: AtomicU64 = AtomicU64::new(0);
    static VK_DRAW_NS: AtomicU64 = AtomicU64::new(0);
    static VK_RESOLVE_BUF_NS: AtomicU64 = AtomicU64::new(0);
    static VK_BIND_DESC_NS: AtomicU64 = AtomicU64::new(0);
    static VK_DESC_ALLOCS: AtomicU64 = AtomicU64::new(0);
    static VK_SUBMIT_NS: AtomicU64 = AtomicU64::new(0);
    static VK_SUBMIT_CNT: AtomicU64 = AtomicU64::new(0);
    static VK_WAIT_FENCE_NS: AtomicU64 = AtomicU64::new(0);
    static VK_WAIT_FENCE_CNT: AtomicU64 = AtomicU64::new(0);
    static GPU_DISPATCH_NS: AtomicU64 = AtomicU64::new(0);
    static GPU_WAIT_FIFO_NS: AtomicU64 = AtomicU64::new(0);
    static GPU_PRESENT_NS: AtomicU64 = AtomicU64::new(0);
    static TIER1_CNT: AtomicU64 = AtomicU64::new(0);
    static TIER1_NS: AtomicU64 = AtomicU64::new(0);
    static GPU_STATE_GROUPS_NS: AtomicU64 = AtomicU64::new(0);
    static GPU_COMMIT_TEX_NS: AtomicU64 = AtomicU64::new(0);
    static GPU_COMMIT_BUF_NS: AtomicU64 = AtomicU64::new(0);
    static GPU_UBO_NS: AtomicU64 = AtomicU64::new(0);
    static GPU_MACRO_NS: AtomicU64 = AtomicU64::new(0);
    static GPU_SUB1_NS: AtomicU64 = AtomicU64::new(0);
    static GPU_SUB2_NS: AtomicU64 = AtomicU64::new(0);
    static GPU_SUB3_NS: AtomicU64 = AtomicU64::new(0);
    static GPU_SUB4_NS: AtomicU64 = AtomicU64::new(0);
    static DMA_2D_CNT: AtomicU64 = AtomicU64::new(0);
    static DMA_2D_NS: AtomicU64 = AtomicU64::new(0);
    static DMA_1D_COPY_CNT: AtomicU64 = AtomicU64::new(0);
    static DMA_1D_COPY_NS: AtomicU64 = AtomicU64::new(0);
    static DMA_1D_CLEAR_CNT: AtomicU64 = AtomicU64::new(0);
    static DMA_1D_CLEAR_NS: AtomicU64 = AtomicU64::new(0);
    static DMA_1D_GOB_CNT: AtomicU64 = AtomicU64::new(0);
    static DMA_1D_GOB_NS: AtomicU64 = AtomicU64::new(0);
    static VK_BUF_SET_NS: AtomicU64 = AtomicU64::new(0);
    static VK_BUF_SET_CNT: AtomicU64 = AtomicU64::new(0);
    static VK_BUF_SET_GPU_CNT: AtomicU64 = AtomicU64::new(0);
    static GPU_SUB0_CNT: AtomicU64 = AtomicU64::new(0);
    static GPU_SUB0_NS: AtomicU64 = AtomicU64::new(0);

    /// Returns `true` when `RYUJINX_PERF_PROFILE` is set in the environment.
    #[inline]
    #[must_use]
    pub fn enabled() -> bool {
        *ENABLED.get_or_init(|| std::env::var_os("RYUJINX_PERF_PROFILE").is_some())
    }

    /// Record a shader translation miss duration (`ns`).
    #[inline]
    pub fn record_shader_translate(ns: u64) {
        SHADER_TRANSLATE_NS.fetch_add(ns, Ordering::Relaxed);
        SHADER_TRANSLATE_CNT.fetch_add(1, Ordering::Relaxed);
    }

    /// Record a host `create_program` duration (`ns`).
    #[inline]
    pub fn record_shader_create_prog(ns: u64) {
        SHADER_CREATE_PROG_NS.fetch_add(ns, Ordering::Relaxed);
    }

    /// Record a Vulkan pipeline / GPL library compilation duration (`ns`).
    #[inline]
    pub fn record_vk_pso_compile(ns: u64) {
        VK_PSO_COMPILE_NS.fetch_add(ns, Ordering::Relaxed);
        VK_PSO_COMPILE_CNT.fetch_add(1, Ordering::Relaxed);
    }

    /// Record a Vulkan graphics draw duration (`ns`).
    #[inline]
    pub fn record_vk_draw(ns: u64) {
        VK_DRAW_CALLS.fetch_add(1, Ordering::Relaxed);
        VK_DRAW_NS.fetch_add(ns, Ordering::Relaxed);
    }

    /// Record buffer resolution duration (`ns`).
    #[inline]
    pub fn record_vk_resolve_buf(ns: u64) {
        VK_RESOLVE_BUF_NS.fetch_add(ns, Ordering::Relaxed);
    }

    /// Record descriptor bind duration (`ns`).
    #[inline]
    pub fn record_vk_bind_desc(ns: u64) {
        VK_BIND_DESC_NS.fetch_add(ns, Ordering::Relaxed);
    }

    /// Record a descriptor set pool allocation.
    #[inline]
    pub fn record_vk_desc_alloc() {
        VK_DESC_ALLOCS.fetch_add(1, Ordering::Relaxed);
    }

    /// Record a `vkQueueSubmit` call duration (`ns`).
    #[inline]
    pub fn record_vk_submit(ns: u64) {
        VK_SUBMIT_NS.fetch_add(ns, Ordering::Relaxed);
        VK_SUBMIT_CNT.fetch_add(1, Ordering::Relaxed);
    }

    /// Record a blocking `vkWaitForFences` call duration (`ns`).
    #[inline]
    pub fn record_vk_wait_fence(ns: u64) {
        VK_WAIT_FENCE_NS.fetch_add(ns, Ordering::Relaxed);
        VK_WAIT_FENCE_CNT.fetch_add(1, Ordering::Relaxed);
    }

    /// Record `GPU.MainThread` `dispatch_calls` time (`ns`).
    #[inline]
    pub fn record_gpu_dispatch(ns: u64) {
        GPU_DISPATCH_NS.fetch_add(ns, Ordering::Relaxed);
    }

    /// Record `GPU.MainThread` `wait_for_commands` time (`ns`).
    #[inline]
    pub fn record_gpu_wait_fifo(ns: u64) {
        GPU_WAIT_FIFO_NS.fetch_add(ns, Ordering::Relaxed);
    }

    /// Record `GPU.MainThread` `present` time (`ns`).
    #[inline]
    pub fn record_gpu_present(ns: u64) {
        GPU_PRESENT_NS.fetch_add(ns, Ordering::Relaxed);
    }

    /// Record a completed Tier-1 JIT compile duration (`ns`).
    #[inline]
    pub fn record_tier1(ns: u64) {
        TIER1_CNT.fetch_add(1, Ordering::Relaxed);
        TIER1_NS.fetch_add(ns, Ordering::Relaxed);
    }

    /// Record `StateUpdater::run_dirty_groups` duration (`ns`).
    #[inline]
    pub fn record_gpu_state_groups(ns: u64) {
        GPU_STATE_GROUPS_NS.fetch_add(ns, Ordering::Relaxed);
    }

    /// Record `StateUpdater::commit_texture_bindings` duration (`ns`).
    #[inline]
    pub fn record_gpu_commit_tex(ns: u64) {
        GPU_COMMIT_TEX_NS.fetch_add(ns, Ordering::Relaxed);
    }

    /// Record `BufferManager::commit_graphics_bindings` duration (`ns`).
    #[inline]
    pub fn record_gpu_commit_buf(ns: u64) {
        GPU_COMMIT_BUF_NS.fetch_add(ns, Ordering::Relaxed);
    }

    /// Record UBO bulk update / flush duration (`ns`).
    #[inline]
    pub fn record_gpu_ubo(ns: u64) {
        GPU_UBO_NS.fetch_add(ns, Ordering::Relaxed);
    }

    /// Record `execute_macro` duration (`ns`).
    #[inline]
    pub fn record_gpu_macro(ns: u64) {
        GPU_MACRO_NS.fetch_add(ns, Ordering::Relaxed);
    }

    /// Record subchannel 1 (Compute) duration (`ns`).
    #[inline]
    pub fn record_gpu_sub1(ns: u64) {
        GPU_SUB1_NS.fetch_add(ns, Ordering::Relaxed);
    }

    /// Record subchannel 2 (I2M) duration (`ns`).
    #[inline]
    pub fn record_gpu_sub2(ns: u64) {
        GPU_SUB2_NS.fetch_add(ns, Ordering::Relaxed);
    }

    /// Record subchannel 3 (2D) duration (`ns`).
    #[inline]
    pub fn record_gpu_sub3(ns: u64) {
        GPU_SUB3_NS.fetch_add(ns, Ordering::Relaxed);
    }

    /// Record subchannel 4 (DMA) duration (`ns`).
    #[inline]
    pub fn record_gpu_sub4(ns: u64) {
        GPU_SUB4_NS.fetch_add(ns, Ordering::Relaxed);
    }

    /// Record DMA 2D copy duration (`ns`).
    #[inline]
    pub fn record_dma_2d(ns: u64) {
        DMA_2D_CNT.fetch_add(1, Ordering::Relaxed);
        DMA_2D_NS.fetch_add(ns, Ordering::Relaxed);
    }

    /// Record DMA 1D buffer copy duration (`ns`).
    #[inline]
    pub fn record_dma_1d_copy(ns: u64) {
        DMA_1D_COPY_CNT.fetch_add(1, Ordering::Relaxed);
        DMA_1D_COPY_NS.fetch_add(ns, Ordering::Relaxed);
    }

    /// Record DMA 1D buffer clear duration (`ns`).
    #[inline]
    pub fn record_dma_1d_clear(ns: u64) {
        DMA_1D_CLEAR_CNT.fetch_add(1, Ordering::Relaxed);
        DMA_1D_CLEAR_NS.fetch_add(ns, Ordering::Relaxed);
    }

    /// Record DMA 1D GOB swizzle copy duration (`ns`).
    #[inline]
    pub fn record_dma_1d_gob(ns: u64) {
        DMA_1D_GOB_CNT.fetch_add(1, Ordering::Relaxed);
        DMA_1D_GOB_NS.fetch_add(ns, Ordering::Relaxed);
    }

    /// Record `Vulkan` `BufferRegistry::set_data` duration (`ns`).
    #[inline]
    pub fn record_vk_buf_set(ns: u64, gpu_path: bool) {
        VK_BUF_SET_NS.fetch_add(ns, Ordering::Relaxed);
        VK_BUF_SET_CNT.fetch_add(1, Ordering::Relaxed);
        if gpu_path {
            VK_BUF_SET_GPU_CNT.fetch_add(1, Ordering::Relaxed);
        }
    }

    /// Record `ChannelProcessorContext::write_subchannel(0, ...)` duration (`ns`).
    #[inline]
    pub fn record_gpu_sub0(ns: u64) {
        GPU_SUB0_CNT.fetch_add(1, Ordering::Relaxed);
        GPU_SUB0_NS.fetch_add(ns, Ordering::Relaxed);
    }

    /// Capture a point-in-time snapshot of all profiler counters.
    #[must_use]
    pub fn snapshot() -> PerfSnapshot {
        PerfSnapshot {
            shader_translate_ns: SHADER_TRANSLATE_NS.load(Ordering::Relaxed),
            shader_translate_cnt: SHADER_TRANSLATE_CNT.load(Ordering::Relaxed),
            shader_create_prog_ns: SHADER_CREATE_PROG_NS.load(Ordering::Relaxed),
            vk_pso_compile_ns: VK_PSO_COMPILE_NS.load(Ordering::Relaxed),
            vk_pso_compile_cnt: VK_PSO_COMPILE_CNT.load(Ordering::Relaxed),
            vk_draw_calls: VK_DRAW_CALLS.load(Ordering::Relaxed),
            vk_draw_ns: VK_DRAW_NS.load(Ordering::Relaxed),
            vk_resolve_buf_ns: VK_RESOLVE_BUF_NS.load(Ordering::Relaxed),
            vk_bind_desc_ns: VK_BIND_DESC_NS.load(Ordering::Relaxed),
            vk_desc_allocs: VK_DESC_ALLOCS.load(Ordering::Relaxed),
            vk_submit_ns: VK_SUBMIT_NS.load(Ordering::Relaxed),
            vk_submit_cnt: VK_SUBMIT_CNT.load(Ordering::Relaxed),
            vk_wait_fence_ns: VK_WAIT_FENCE_NS.load(Ordering::Relaxed),
            vk_wait_fence_cnt: VK_WAIT_FENCE_CNT.load(Ordering::Relaxed),
            gpu_dispatch_ns: GPU_DISPATCH_NS.load(Ordering::Relaxed),
            gpu_wait_fifo_ns: GPU_WAIT_FIFO_NS.load(Ordering::Relaxed),
            gpu_present_ns: GPU_PRESENT_NS.load(Ordering::Relaxed),
            tier1_cnt: TIER1_CNT.load(Ordering::Relaxed),
            tier1_ns: TIER1_NS.load(Ordering::Relaxed),
            gpu_state_groups_ns: GPU_STATE_GROUPS_NS.load(Ordering::Relaxed),
            gpu_commit_tex_ns: GPU_COMMIT_TEX_NS.load(Ordering::Relaxed),
            gpu_commit_buf_ns: GPU_COMMIT_BUF_NS.load(Ordering::Relaxed),
            gpu_ubo_ns: GPU_UBO_NS.load(Ordering::Relaxed),
            gpu_macro_ns: GPU_MACRO_NS.load(Ordering::Relaxed),
            gpu_sub1_ns: GPU_SUB1_NS.load(Ordering::Relaxed),
            gpu_sub2_ns: GPU_SUB2_NS.load(Ordering::Relaxed),
            gpu_sub3_ns: GPU_SUB3_NS.load(Ordering::Relaxed),
            gpu_sub4_ns: GPU_SUB4_NS.load(Ordering::Relaxed),
            dma_2d_cnt: DMA_2D_CNT.load(Ordering::Relaxed),
            dma_2d_ns: DMA_2D_NS.load(Ordering::Relaxed),
            dma_1d_copy_cnt: DMA_1D_COPY_CNT.load(Ordering::Relaxed),
            dma_1d_copy_ns: DMA_1D_COPY_NS.load(Ordering::Relaxed),
            dma_1d_clear_cnt: DMA_1D_CLEAR_CNT.load(Ordering::Relaxed),
            dma_1d_clear_ns: DMA_1D_CLEAR_NS.load(Ordering::Relaxed),
            dma_1d_gob_cnt: DMA_1D_GOB_CNT.load(Ordering::Relaxed),
            dma_1d_gob_ns: DMA_1D_GOB_NS.load(Ordering::Relaxed),
            vk_buf_set_ns: VK_BUF_SET_NS.load(Ordering::Relaxed),
            vk_buf_set_cnt: VK_BUF_SET_CNT.load(Ordering::Relaxed),
            vk_buf_set_gpu_cnt: VK_BUF_SET_GPU_CNT.load(Ordering::Relaxed),
            gpu_sub0_cnt: GPU_SUB0_CNT.load(Ordering::Relaxed),
            gpu_sub0_ns: GPU_SUB0_NS.load(Ordering::Relaxed),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Serializes tests that hold a global `JitCompileGuard` against tests that
    /// assert `guest_system_tick` advances across a short sleep.
    static JIT_CLOCK_TEST_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

    #[test]
    fn elapsed_is_monotonic() {
        let a = PerformanceCounter::elapsed_nanoseconds();
        let b = PerformanceCounter::elapsed_nanoseconds();
        assert!(b >= a);
    }

    #[test]
    fn elapsed_milliseconds_consistent() {
        let ns = PerformanceCounter::elapsed_nanoseconds();
        let ms = PerformanceCounter::elapsed_milliseconds();
        // The millisecond value should be roughly ns / 1_000_000 (within 1ms tolerance).
        assert!(ms <= ns / 1_000_000 + 1);
    }

    #[test]
    fn constants_are_correct() {
        assert_eq!(PerformanceCounter::NANOS_PER_SECOND, 1_000_000_000);
        assert_eq!(
            PerformanceCounter::NANOS_PER_MINUTE,
            60 * PerformanceCounter::NANOS_PER_SECOND
        );
        assert_eq!(
            PerformanceCounter::NANOS_PER_HOUR,
            60 * PerformanceCounter::NANOS_PER_MINUTE
        );
        assert_eq!(
            PerformanceCounter::NANOS_PER_DAY,
            24 * PerformanceCounter::NANOS_PER_HOUR
        );
    }

    #[test]
    fn elapsed_microseconds_consistent() {
        let ns = PerformanceCounter::elapsed_nanoseconds();
        let us = PerformanceCounter::elapsed_microseconds();
        assert!(us <= ns / 1_000 + 1);
    }

    #[test]
    fn restart_is_callable() {
        // restart() is a no-op after OnceLock is initialized, but should not panic
        PerformanceCounter::restart();
    }

    #[test]
    fn guest_system_tick_is_monotonic() {
        let _lock = JIT_CLOCK_TEST_LOCK
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let a = PerformanceCounter::guest_system_tick();
        std::thread::sleep(std::time::Duration::from_millis(2));
        let b = PerformanceCounter::guest_system_tick();
        assert!(b > a, "guest_system_tick must advance at 19.2 MHz");
    }

    #[test]
    fn jit_compile_burst_guard_tracks_active_and_quiesce_window() {
        let _lock = JIT_CLOCK_TEST_LOCK
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let before = PerformanceCounter::jit_compile_count();
        let guard = PerformanceCounter::enter_jit_compile();
        assert!(PerformanceCounter::active_jit_compiles() >= 1);
        assert!(PerformanceCounter::jit_compile_count() > before);
        assert!(PerformanceCounter::is_jit_compile_burst_active(0));
        // Virtual guest clock must stay paused while a foreground compile guard is held
        // (and overlapping guards must not double-subtract pause time).
        let paused_t0 = PerformanceCounter::guest_elapsed_nanoseconds();
        let nested = PerformanceCounter::enter_jit_compile();
        std::thread::sleep(std::time::Duration::from_millis(8));
        let paused_t1 = PerformanceCounter::guest_elapsed_nanoseconds();
        assert_eq!(
            paused_t1, paused_t0,
            "guest_elapsed_nanoseconds must remain frozen during active JIT compile"
        );
        drop(nested);
        assert_eq!(
            PerformanceCounter::guest_elapsed_nanoseconds(),
            paused_t0,
            "guest_elapsed_nanoseconds must stay frozen until outer guard drops"
        );
        drop(guard);
        assert_eq!(PerformanceCounter::active_jit_compiles(), 0);
        assert!(PerformanceCounter::jit_compile_count() >= before + 2);
        assert!(PerformanceCounter::is_jit_compile_burst_active(
            PerformanceCounter::NANOS_PER_SECOND
        ));
        let resumed_t0 = PerformanceCounter::guest_elapsed_nanoseconds();
        assert!(
            resumed_t0 >= paused_t0,
            "guest_elapsed_nanoseconds must remain monotonic across resume"
        );
        std::thread::sleep(std::time::Duration::from_millis(5));
        let resumed_t1 = PerformanceCounter::guest_elapsed_nanoseconds();
        assert!(
            resumed_t1 > resumed_t0,
            "guest_elapsed_nanoseconds must resume advancing once JIT compile finishes"
        );
        assert!(!PerformanceCounter::is_jit_compile_burst_active(1_000_000));
    }

    #[test]
    fn speed_multiplier_scales_guest_clock_monotonically() {
        let _lock = JIT_CLOCK_TEST_LOCK
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        PerformanceCounter::set_speed_multiplier(1.0);
        let t0 = PerformanceCounter::guest_elapsed_nanoseconds();
        PerformanceCounter::set_speed_multiplier(2.0);
        assert!((PerformanceCounter::speed_multiplier() - 2.0).abs() < 1e-3);
        let t1 = PerformanceCounter::guest_elapsed_nanoseconds();
        assert!(t1 >= t0, "transition 1x -> 2x must be monotonic");
        let wall_start = Instant::now();
        std::thread::sleep(std::time::Duration::from_millis(20));
        let wall_ns = u64::try_from(wall_start.elapsed().as_nanos()).unwrap_or(u64::MAX);
        let t2 = PerformanceCounter::guest_elapsed_nanoseconds();
        let guest_delta = t2.saturating_sub(t1);
        assert!(
            guest_delta > wall_ns.saturating_mul(3) / 2,
            "at 2.0x speed, guest delta ({guest_delta}ns) must clearly exceed 1.5x wall ({wall_ns}ns)"
        );
        PerformanceCounter::set_speed_multiplier(1.0);
        let t3 = PerformanceCounter::guest_elapsed_nanoseconds();
        assert!(t3 >= t2, "transition 2x -> 1x must be monotonic");
    }
}
