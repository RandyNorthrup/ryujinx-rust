// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! High-resolution performance counter.
//!
//! Provides monotonically increasing timestamps with nanosecond precision,
//! equivalent to C# `Ryujinx.Common.PerformanceCounter` backed by
//! `System.Diagnostics.Stopwatch`.

use std::collections::VecDeque;
use std::sync::atomic::{AtomicU32, AtomicU64, Ordering};
use std::time::Instant;

/// Lazily initialized epoch for relative timestamps.
static EPOCH: std::sync::OnceLock<Instant> = std::sync::OnceLock::new();

/// Switch 1 ARM generic timer frequency (`CNTFRQ_EL0` = 19.2 MHz).
pub const SWITCH_CNTFRQ_HZ: u64 = 19_200_000;

/// Switch 2 (`Ounce` / Tegra T239) ARM generic timer frequency (`CNTFRQ_EL0` = 31.25 MHz),
/// matching `nn::os::GetSystemTickFrequency()`.
pub const SWITCH2_CNTFRQ_HZ: u64 = 31_250_000;

/// Active ARM generic timer frequency (`CNTFRQ_EL0`) for the running title.
static SYSTEM_TICK_FREQ_HZ: AtomicU64 = AtomicU64::new(SWITCH_CNTFRQ_HZ);

/// Sentinel stored in [`JIT_PAUSE_START_NS`] when no foreground JIT compile is active.
const NOT_PAUSED: u64 = u64::MAX;

/// Longest single freeze of the guest clock. Once a pause has lasted this long
/// the clock resumes by itself, even if the compile is still running.
const MAX_JIT_PAUSE_NS: u64 = 250 * PerformanceCounter::NANOS_PER_MILLISECOND;

/// Most time the guest clock may spend frozen within any
/// [`JIT_PAUSE_WINDOW_NS`] of wall time.
const JIT_PAUSE_BUDGET_NS: u64 = 500 * PerformanceCounter::NANOS_PER_MILLISECOND;

/// Sliding window over which [`JIT_PAUSE_BUDGET_NS`] is enforced.
const JIT_PAUSE_WINDOW_NS: u64 = PerformanceCounter::NANOS_PER_SECOND;

/// Pauses ending within the same slot share one [`PauseBudget`] entry, which
/// bounds its history however many compiles finish per second.
const JIT_PAUSE_SLOT_NS: u64 = 10 * PerformanceCounter::NANOS_PER_MILLISECOND;

/// Seqlock retries a guest-clock reader spins through before it starts yielding
/// its time slice to a writer that may have been preempted mid-update.
const CLOCK_SPINS_BEFORE_YIELD: u32 = 64;

/// Number of guest threads currently inside foreground Tier-0 JIT compilation.
static ACTIVE_JIT_COMPILES: AtomicU32 = AtomicU32::new(0);

/// Monotonic count of foreground Tier-0 JIT compilations started or completed.
static JIT_COMPILE_COUNT: AtomicU64 = AtomicU64::new(0);

/// Cumulative host nanoseconds spent inside foreground Tier-0 JIT compilation.
static JIT_COMPILE_TOTAL_NS: AtomicU64 = AtomicU64::new(0);

/// Timestamp (nanoseconds since [`EPOCH`]) when the most recent foreground
/// Tier-0 JIT compile completed (`0` if none has completed yet).
static LAST_JIT_COMPILE_NS: AtomicU64 = AtomicU64::new(0);

/// Seqlock generation protecting [`JIT_PAUSED_TOTAL_NS`], [`JIT_PAUSE_START_NS`]
/// and [`JIT_PAUSE_ALLOWANCE_NS`] (odd while a `0 -> 1` or `1 -> 0` pause
/// transition is being committed).
static JIT_CLOCK_SEQ: AtomicU64 = AtomicU64::new(0);

/// Cumulative wall-clock nanoseconds the guest clock was frozen by foreground
/// Tier-0 JIT compiles (union across concurrent compiles; never double-counted).
static JIT_PAUSED_TOTAL_NS: AtomicU64 = AtomicU64::new(0);

/// Wall-clock timestamp when [`ACTIVE_JIT_COMPILES`] transitioned `0 -> 1`, or
/// [`NOT_PAUSED`] when no foreground JIT compile is active.
static JIT_PAUSE_START_NS: AtomicU64 = AtomicU64::new(NOT_PAUSED);

/// How long the pause that began at [`JIT_PAUSE_START_NS`] may freeze the guest
/// clock. Fixed when the pause begins, so readers agree on when it resumes.
static JIT_PAUSE_ALLOWANCE_NS: AtomicU64 = AtomicU64::new(0);

/// Number of pauses that outlasted their allowance and had the clock resumed.
static JIT_PAUSE_CAP_HITS: AtomicU64 = AtomicU64::new(0);

/// Serializes `0 -> 1` and `1 -> 0` pause transitions and speed-multiplier
/// changes on the guest virtual clock.
static JIT_CLOCK_LOCK: std::sync::Mutex<JitClockState> = std::sync::Mutex::new(JitClockState {
    active: 0,
    budget: PauseBudget::new(),
});

/// Guest clock speed multiplier encoded in thousandths (`1000` = `1.000x`,
/// clamped to `250..=4000` = `0.25x..=4.00x`). Protected for writes by
/// [`JIT_CLOCK_LOCK`] + [`JIT_CLOCK_SEQ`].
static SPEED_MULT_X1000: AtomicU32 = AtomicU32::new(1000);

/// Unscaled JIT-free guest nanoseconds at the last speed-multiplier transition.
static SPEED_BASE_RAW_NS: AtomicU64 = AtomicU64::new(0);

/// Scaled virtual guest nanoseconds at the last speed-multiplier transition.
static SPEED_BASE_SCALED_NS: AtomicU64 = AtomicU64::new(0);

/// Writer-side guest clock state behind [`JIT_CLOCK_LOCK`].
struct JitClockState {
    /// Live [`JitCompileGuard`]s.
    active: u32,
    budget: PauseBudget,
}

/// Recent guest-clock freezes, limiting them to [`JIT_PAUSE_BUDGET_NS`] per
/// sliding [`JIT_PAUSE_WINDOW_NS`].
struct PauseBudget {
    /// `(slot, frozen_ns)` of recent pauses by the slot they ended in, oldest first.
    recent: VecDeque<(u64, u64)>,
    /// Sum of `frozen_ns` over `recent`.
    frozen_ns: u64,
}

impl PauseBudget {
    const fn new() -> Self {
        Self {
            recent: VecDeque::new(),
            frozen_ns: 0,
        }
    }

    /// Longest freeze a pause starting at `now` may cause.
    fn allowance(&mut self, now: u64) -> u64 {
        while let Some(&(slot, frozen)) = self.recent.front() {
            if (slot + 1) * JIT_PAUSE_SLOT_NS + JIT_PAUSE_WINDOW_NS > now {
                break;
            }
            self.recent.pop_front();
            self.frozen_ns -= frozen;
        }
        JIT_PAUSE_BUDGET_NS
            .saturating_sub(self.frozen_ns)
            .min(MAX_JIT_PAUSE_NS)
    }

    /// Records that the clock was frozen for `frozen` nanoseconds up to `end`.
    fn charge(&mut self, end: u64, frozen: u64) {
        if frozen == 0 {
            return;
        }
        self.frozen_ns += frozen;
        let slot = end / JIT_PAUSE_SLOT_NS;
        match self.recent.back_mut() {
            Some((last, total)) if *last == slot => *total += frozen,
            _ => self.recent.push_back((slot, frozen)),
        }
    }
}

/// Nanoseconds a pause that began at `pause_start` has frozen the guest clock for
/// by `now`.
fn frozen_nanoseconds(now: u64, pause_start: u64, allowance: u64) -> u64 {
    if pause_start == NOT_PAUSED {
        0
    } else {
        now.saturating_sub(pause_start).min(allowance)
    }
}

/// Waits before retrying a guest-clock seqlock read.
fn clock_read_backoff(retries: &mut u32) {
    if *retries < CLOCK_SPINS_BEFORE_YIELD {
        *retries += 1;
        std::hint::spin_loop();
    } else {
        std::thread::yield_now();
    }
}

/// Lock-free RAII guard tracking an active foreground Tier-0 JIT compilation.
///
/// Pauses the virtual guest clock ([`PerformanceCounter::guest_elapsed_nanoseconds`])
/// across foreground code generation so guest timers (`KTimeManager`), `CNTPCT_EL0`,
/// `audren` ticks, and `VSync` pacing do not run ahead while a guest CPU core is
/// momentarily stalled inside host JIT compilation. The freeze is bounded to
/// 250 ms per pause and 500 ms per second, so a long or stuck compile cannot stop
/// guest time for good.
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
        let mut clock = JIT_CLOCK_LOCK
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        clock.active = clock.active.saturating_sub(1);
        if clock.active == 0 {
            JIT_CLOCK_SEQ.fetch_add(1, Ordering::AcqRel);
            let pause_end = PerformanceCounter::elapsed_nanoseconds();
            let pause_start = JIT_PAUSE_START_NS.swap(NOT_PAUSED, Ordering::Release);
            let allowance = JIT_PAUSE_ALLOWANCE_NS.load(Ordering::Relaxed);
            let frozen = frozen_nanoseconds(pause_end, pause_start, allowance);
            JIT_PAUSED_TOTAL_NS.fetch_add(frozen, Ordering::Release);
            JIT_CLOCK_SEQ.fetch_add(1, Ordering::Release);
            if pause_start != NOT_PAUSED {
                clock.budget.charge(pause_start + frozen, frozen);
                if pause_end.saturating_sub(pause_start) > allowance {
                    JIT_PAUSE_CAP_HITS.fetch_add(1, Ordering::Relaxed);
                }
            }
        }
        ACTIVE_JIT_COMPILES.store(clock.active, Ordering::Release);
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
    /// compilation and advancing 1:1 with host wall time otherwise. One pause
    /// lasts at most 250 ms, and pauses add up to at most 500 ms per second.
    ///
    /// Lock-free on the hot path (seqlock over the clock atomics); eliminates
    /// cross-thread cold-JIT timer skew where `KTimeManager` timeouts,
    /// `CNTPCT_EL0`, `audren` ticks, or `VSync` fire prematurely while a guest
    /// core is stalled inside Cranelift codegen.
    #[must_use]
    pub fn guest_elapsed_nanoseconds() -> u64 {
        let seq0 = JIT_CLOCK_SEQ.load(Ordering::Acquire);
        if seq0 == 0 && SPEED_MULT_X1000.load(Ordering::Acquire) == 1000 {
            let now = Self::elapsed_nanoseconds();
            if JIT_CLOCK_SEQ.load(Ordering::Acquire) == 0 {
                return now;
            }
        }
        let mut retries = 0;
        loop {
            let seq1 = JIT_CLOCK_SEQ.load(Ordering::Acquire);
            if (seq1 & 1) != 0 {
                clock_read_backoff(&mut retries);
                continue;
            }
            let paused_total = JIT_PAUSED_TOTAL_NS.load(Ordering::Acquire);
            let pause_start = JIT_PAUSE_START_NS.load(Ordering::Acquire);
            let allowance = JIT_PAUSE_ALLOWANCE_NS.load(Ordering::Acquire);
            let mult_x1000 = SPEED_MULT_X1000.load(Ordering::Acquire);
            let base_raw = SPEED_BASE_RAW_NS.load(Ordering::Acquire);
            let base_scaled = SPEED_BASE_SCALED_NS.load(Ordering::Acquire);
            let now = Self::elapsed_nanoseconds();
            let seq2 = JIT_CLOCK_SEQ.load(Ordering::Acquire);
            if seq1 == seq2 {
                let frozen = frozen_nanoseconds(now, pause_start, allowance);
                let raw_guest_ns = now.saturating_sub(frozen).saturating_sub(paused_total);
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
            clock_read_backoff(&mut retries);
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
        let _clock = JIT_CLOCK_LOCK
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let old_mult_x1000 = SPEED_MULT_X1000.load(Ordering::Relaxed);
        if old_mult_x1000 == new_mult_x1000 {
            return;
        }
        JIT_CLOCK_SEQ.fetch_add(1, Ordering::AcqRel);
        let paused_total = JIT_PAUSED_TOTAL_NS.load(Ordering::Relaxed);
        let pause_start = JIT_PAUSE_START_NS.load(Ordering::Relaxed);
        let allowance = JIT_PAUSE_ALLOWANCE_NS.load(Ordering::Relaxed);
        let now = Self::elapsed_nanoseconds();
        let frozen = frozen_nanoseconds(now, pause_start, allowance);
        let raw_guest_ns = now.saturating_sub(frozen).saturating_sub(paused_total);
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

    /// Configures the active ARM generic timer frequency (`CNTFRQ_EL0`):
    /// [`SWITCH_CNTFRQ_HZ`] (`19.2 MHz`) for Switch 1 titles or
    /// [`SWITCH2_CNTFRQ_HZ`] (`31.25 MHz`) for Switch 2 titles.
    pub fn set_system_tick_frequency(freq_hz: u64) {
        let clamped = if freq_hz == 0 {
            SWITCH_CNTFRQ_HZ
        } else {
            freq_hz
        };
        SYSTEM_TICK_FREQ_HZ.store(clamped, Ordering::Release);
    }

    /// Returns the active ARM generic timer frequency (`CNTFRQ_EL0`) in Hz.
    #[must_use]
    pub fn system_tick_frequency() -> u64 {
        SYSTEM_TICK_FREQ_HZ.load(Ordering::Acquire)
    }

    /// Converts guest-virtual nanoseconds to system counter ticks at `freq_hz`.
    #[inline]
    #[must_use]
    pub fn ticks_from_nanoseconds(ns: u64, freq_hz: u64) -> u64 {
        match freq_hz {
            // Switch 2 (31.25 MHz): 31_250_000 / 1_000_000_000 == 1 / 32 exactly.
            SWITCH2_CNTFRQ_HZ => ns >> 5,
            // Switch 1 (19.2 MHz): 19_200_000 / 1_000_000_000 == 12 / 625 exactly.
            // Split `ns = 625 * q + r` so both divisions use 64-bit magic
            // multiply-shift (zero `div` / `__udivti3`) and stay exact for all `u64`.
            SWITCH_CNTFRQ_HZ => {
                let q = ns / 625;
                let r = ns - q * 625;
                q * 12 + (r * 12) / 625
            }
            _ => u64::try_from(
                u128::from(ns).saturating_mul(u128::from(freq_hz))
                    / u128::from(Self::NANOS_PER_SECOND),
            )
            .unwrap_or(u64::MAX),
        }
    }

    /// Unified monotonic Switch system counter (`19.2 MHz` on Switch 1, `31.25 MHz`
    /// on Switch 2) shared by `MRS CNTPCT_EL0`/`CNTVCT_EL0` and `svcGetSystemTick`.
    #[must_use]
    pub fn guest_system_tick() -> u64 {
        Self::ticks_from_nanoseconds(
            Self::guest_elapsed_nanoseconds(),
            Self::system_tick_frequency(),
        )
    }

    /// Mark the calling thread as executing foreground Tier-0 JIT compilation.
    #[must_use]
    pub fn enter_jit_compile() -> JitCompileGuard {
        let start_ns = Self::elapsed_nanoseconds();
        {
            let mut clock = JIT_CLOCK_LOCK
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            if clock.active == 0 {
                let allowance = clock.budget.allowance(Self::elapsed_nanoseconds());
                JIT_CLOCK_SEQ.fetch_add(1, Ordering::AcqRel);
                let pause_at = Self::elapsed_nanoseconds();
                JIT_PAUSE_ALLOWANCE_NS.store(allowance, Ordering::Release);
                JIT_PAUSE_START_NS.store(pause_at, Ordering::Release);
                JIT_CLOCK_SEQ.fetch_add(1, Ordering::Release);
            }
            clock.active += 1;
            ACTIVE_JIT_COMPILES.store(clock.active, Ordering::Release);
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

    /// Cumulative nanoseconds that finished foreground Tier-0 JIT compiles froze
    /// the guest clock for.
    #[must_use]
    pub fn jit_clock_paused_nanoseconds() -> u64 {
        JIT_PAUSED_TOTAL_NS.load(Ordering::Acquire)
    }

    /// Number of finished guest-clock pauses that outlasted the 250 ms pause
    /// limit or the 500 ms per second budget, so the clock resumed early.
    #[must_use]
    pub fn jit_clock_pause_cap_hits() -> u64 {
        JIT_PAUSE_CAP_HITS.load(Ordering::Relaxed)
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
        /// Vulkan hardware GPU execution time from `VK_QUERY_TYPE_TIMESTAMP` (ns).
        pub vk_gpu_busy_ns: u64,
        /// Number of `vkCmdBeginRenderPass` calls recorded.
        pub vk_rp_begins: u64,
        /// Number of `vkCmdEndRenderPass` calls recorded.
        pub vk_rp_ends: u64,
        /// Number of `Pipeline::barrier` / `command_buffer_barrier` calls.
        pub vk_barriers_all: u64,
        /// Number of `Pipeline::texture_barrier` / `texture_barrier_tiled` calls.
        pub vk_barriers_tex: u64,
        /// Number of buffer upload batch pre/post barriers.
        pub vk_barriers_buf: u64,
        /// Number of color target clears.
        pub vk_clears_color: u64,
        /// Number of depth-stencil target clears.
        pub vk_clears_ds: u64,
        /// Number of compute `vkCmdDispatch` calls.
        pub vk_computes: u64,
        /// Number of image copies/blits/resolves (`record_batched` transfer ops).
        pub vk_img_transfers: u64,
        /// Blocking `vkWaitForFences` breakdown by caller (ns): ring full, UAB cap, `wait_submission`, `flush_and_wait`, `wait_sync`.
        pub vk_wait_ring_ns: u64,
        /// Blocking `vkWaitForFences` in UAB descriptor headroom/reclaim (ns).
        pub vk_wait_uab_ns: u64,
        /// Blocking `vkWaitForFences` in `wait_submission` (ns).
        pub vk_wait_sub_ns: u64,
        /// Blocking `vkWaitForFences` in `flush_and_wait` (ns).
        pub vk_wait_flush_ns: u64,
        /// Blocking `vkWaitForFences` in `wait_sync` (ns).
        pub vk_wait_sync_ns: u64,
        /// Blocking `wait_timeline_value` in `BufferRegistry::get_data` / `read_quad` (ns).
        pub vk_wait_buf_ns: u64,
        /// Blocking `wait_timeline_value` in `AsyncCounterSpan::flush_and_resolve` (ns).
        pub vk_wait_qry_ns: u64,
        /// `end_render_pass` reason breakdown: `rt_change`, `buf_upload`, `cond_render`, compute, batched, flush.
        pub vk_rpe_rt: u64,
        /// `end_render_pass` caused by buffer upload batch.
        pub vk_rpe_buf: u64,
        /// `end_render_pass` caused by conditional rendering query copy.
        pub vk_rpe_cond: u64,
        /// `end_render_pass` caused by compute dispatch.
        pub vk_rpe_comp: u64,
        /// `end_render_pass` caused by `record_batched` (copies/blits/resolves).
        pub vk_rpe_batched: u64,
        /// `end_render_pass` caused by `NeedsMirrorFlush` in `execute_draw`.
        pub vk_rpe_mirror: u64,
        /// `end_render_pass` caused by query pool reset in `execute_draw`.
        pub vk_rpe_query: u64,
        /// `end_render_pass` caused by texture upload in `VulkanDevice`.
        pub vk_rpe_tex_up: u64,
        /// `end_render_pass` caused by buffer read/fill/copy.
        pub vk_rpe_buf_cp: u64,
        /// `end_render_pass` caused by command buffer flush / present / one-time submit.
        pub vk_rpe_flush: u64,
        /// `end_render_pass` caused by mid-pass image layout transitions.
        pub vk_rpe_lay: u64,
        /// `end_render_pass` caused by miscellaneous operations.
        pub vk_rpe_other: u64,
        /// Count of clears coalesced/executed via `LOAD_OP_CLEAR`.
        pub vk_rp_fast_clears: u64,
        /// Time spent in subchannel-1 (Compute) macro execution (ns).
        pub gpu_m_sub1_ns: u64,
        /// Time spent in BDA sync (`restore_evicted` + `prepare_bda_sync` + `sync_bda_page_table`) (ns).
        pub gpu_m_bda_ns: u64,
        /// Time spent in `StateUpdater::update_storage_buffers` (ns).
        pub gpu_m_ssbo_ns: u64,
        /// Time spent in post-group and post-texture shader/RT reloads (ns).
        pub gpu_m_post_ns: u64,
        /// Time spent in draw conditional-render checks and draw dispatch (ns).
        pub gpu_m_draw_ns: u64,
        /// Number of synchronous `BatchStream::invoke` round-trips to the GAL render thread.
        pub gal_m_invk_cnt: u64,
        /// Time spent blocked inside `BatchStream::invoke` (ns).
        pub gal_m_invk_ns: u64,
        /// Per-callsite `BatchStream::invoke_tagged` round-trip counts.
        pub gal_invk_site_cnt: [u64; GAL_INVK_SITE_COUNT],
        /// Per-callsite `BatchStream::invoke_tagged` blocked durations (ns).
        pub gal_invk_site_ns: [u64; GAL_INVK_SITE_COUNT],
    }

    /// Number of distinct `BatchStream::invoke_tagged` callsite buckets.
    pub const GAL_INVK_SITE_COUNT: usize = 12;

    /// Human-readable labels for each `BatchStream::invoke_tagged` callsite bucket.
    pub const GAL_INVK_SITE_NAMES: [&str; GAL_INVK_SITE_COUNT] = [
        "other",
        "tex_get_data",
        "counter_flush",
        "counter_reserve",
        "get_bda",
        "create_buf_sparse",
        "get_buf_data",
        "get_stream_ptr",
        "create_view",
        "prog_link",
        "create_res",
        "sync_flush",
    ];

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
    static VK_GPU_BUSY_NS: AtomicU64 = AtomicU64::new(0);
    static VK_RP_BEGINS: AtomicU64 = AtomicU64::new(0);
    static VK_RP_ENDS: AtomicU64 = AtomicU64::new(0);
    static VK_BARRIERS_ALL: AtomicU64 = AtomicU64::new(0);
    static VK_BARRIERS_TEX: AtomicU64 = AtomicU64::new(0);
    static VK_BARRIERS_BUF: AtomicU64 = AtomicU64::new(0);
    static VK_CLEARS_COLOR: AtomicU64 = AtomicU64::new(0);
    static VK_CLEARS_DS: AtomicU64 = AtomicU64::new(0);
    static VK_COMPUTES: AtomicU64 = AtomicU64::new(0);
    static VK_IMG_TRANSFERS: AtomicU64 = AtomicU64::new(0);
    static VK_WAIT_RING_NS: AtomicU64 = AtomicU64::new(0);
    static VK_WAIT_UAB_NS: AtomicU64 = AtomicU64::new(0);
    static VK_WAIT_SUB_NS: AtomicU64 = AtomicU64::new(0);
    static VK_WAIT_FLUSH_NS: AtomicU64 = AtomicU64::new(0);
    static VK_WAIT_SYNC_NS: AtomicU64 = AtomicU64::new(0);
    static VK_WAIT_BUF_NS: AtomicU64 = AtomicU64::new(0);
    static VK_WAIT_QRY_NS: AtomicU64 = AtomicU64::new(0);
    static VK_RPE_RT: AtomicU64 = AtomicU64::new(0);
    static VK_RPE_BUF: AtomicU64 = AtomicU64::new(0);
    static VK_RPE_COND: AtomicU64 = AtomicU64::new(0);
    static VK_RPE_COMP: AtomicU64 = AtomicU64::new(0);
    static VK_RPE_BATCHED: AtomicU64 = AtomicU64::new(0);
    static VK_RPE_MIRROR: AtomicU64 = AtomicU64::new(0);
    static VK_RPE_QUERY: AtomicU64 = AtomicU64::new(0);
    static VK_RPE_TEX_UP: AtomicU64 = AtomicU64::new(0);
    static VK_RPE_BUF_CP: AtomicU64 = AtomicU64::new(0);
    static VK_RPE_FLUSH: AtomicU64 = AtomicU64::new(0);
    static VK_RPE_LAY: AtomicU64 = AtomicU64::new(0);
    static VK_RPE_OTHER: AtomicU64 = AtomicU64::new(0);
    static VK_RP_FAST_CLEARS: AtomicU64 = AtomicU64::new(0);
    static GPU_M_SUB1_NS: AtomicU64 = AtomicU64::new(0);
    static GPU_M_BDA_NS: AtomicU64 = AtomicU64::new(0);
    static GPU_M_SSBO_NS: AtomicU64 = AtomicU64::new(0);
    static GPU_M_POST_NS: AtomicU64 = AtomicU64::new(0);
    static GPU_M_DRAW_NS: AtomicU64 = AtomicU64::new(0);
    static GAL_M_INVK_CNT: AtomicU64 = AtomicU64::new(0);
    static GAL_M_INVK_NS: AtomicU64 = AtomicU64::new(0);
    static GAL_INVK_SITE_CNT: [AtomicU64; GAL_INVK_SITE_COUNT] =
        [const { AtomicU64::new(0) }; GAL_INVK_SITE_COUNT];
    static GAL_INVK_SITE_NS: [AtomicU64; GAL_INVK_SITE_COUNT] =
        [const { AtomicU64::new(0) }; GAL_INVK_SITE_COUNT];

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

    /// Record Vulkan GPU hardware execution duration from timestamp queries (`ns`).
    #[inline]
    pub fn record_vk_gpu_busy(ns: u64) {
        VK_GPU_BUSY_NS.fetch_add(ns, Ordering::Relaxed);
    }

    /// Record a `vkCmdBeginRenderPass` call.
    #[inline]
    pub fn record_vk_rp_begin() {
        VK_RP_BEGINS.fetch_add(1, Ordering::Relaxed);
    }

    /// Record a `vkCmdEndRenderPass` call.
    #[inline]
    pub fn record_vk_rp_end() {
        VK_RP_ENDS.fetch_add(1, Ordering::Relaxed);
    }

    /// Record a global `Pipeline::barrier` call.
    #[inline]
    pub fn record_vk_barrier_all() {
        VK_BARRIERS_ALL.fetch_add(1, Ordering::Relaxed);
    }

    /// Record a `Pipeline::texture_barrier` / `texture_barrier_tiled` call.
    #[inline]
    pub fn record_vk_barrier_tex() {
        VK_BARRIERS_TEX.fetch_add(1, Ordering::Relaxed);
    }

    /// Record a buffer upload batch barrier.
    #[inline]
    pub fn record_vk_barrier_buf() {
        VK_BARRIERS_BUF.fetch_add(1, Ordering::Relaxed);
    }

    /// Record a color render-target clear.
    #[inline]
    pub fn record_vk_clear_color() {
        VK_CLEARS_COLOR.fetch_add(1, Ordering::Relaxed);
    }

    /// Record a depth-stencil render-target clear.
    #[inline]
    pub fn record_vk_clear_ds() {
        VK_CLEARS_DS.fetch_add(1, Ordering::Relaxed);
    }

    /// Record a Vulkan compute dispatch.
    #[inline]
    pub fn record_vk_compute() {
        VK_COMPUTES.fetch_add(1, Ordering::Relaxed);
    }

    /// Record a Vulkan image copy/blit/resolve transfer.
    #[inline]
    pub fn record_vk_img_transfer() {
        VK_IMG_TRANSFERS.fetch_add(1, Ordering::Relaxed);
    }

    /// Record a blocking wait duration tagged by caller
    /// (`0=ring, 1=uab, 2=sub, 3=flush, 4=sync, 5=buf, 6=qry`).
    #[inline]
    pub fn record_vk_wait_reason(reason: u8, ns: u64) {
        match reason {
            0 => VK_WAIT_RING_NS.fetch_add(ns, Ordering::Relaxed),
            1 => VK_WAIT_UAB_NS.fetch_add(ns, Ordering::Relaxed),
            2 => VK_WAIT_SUB_NS.fetch_add(ns, Ordering::Relaxed),
            3 => VK_WAIT_FLUSH_NS.fetch_add(ns, Ordering::Relaxed),
            4 => VK_WAIT_SYNC_NS.fetch_add(ns, Ordering::Relaxed),
            5 => VK_WAIT_BUF_NS.fetch_add(ns, Ordering::Relaxed),
            _ => VK_WAIT_QRY_NS.fetch_add(ns, Ordering::Relaxed),
        };
    }

    /// Record a `LOAD_OP_CLEAR` fast-clear render pass begin.
    #[inline]
    pub fn record_vk_rp_fast_clear() {
        VK_RP_FAST_CLEARS.fetch_add(1, Ordering::Relaxed);
    }

    /// Record subchannel-1 (Compute) macro execution duration (`ns`).
    #[inline]
    pub fn record_gpu_m_sub1(ns: u64) {
        GPU_M_SUB1_NS.fetch_add(ns, Ordering::Relaxed);
    }

    /// Record BDA sync duration (`ns`).
    #[inline]
    pub fn record_gpu_m_bda(ns: u64) {
        GPU_M_BDA_NS.fetch_add(ns, Ordering::Relaxed);
    }

    /// Record `StateUpdater::update_storage_buffers` duration (`ns`).
    #[inline]
    pub fn record_gpu_m_ssbo(ns: u64) {
        GPU_M_SSBO_NS.fetch_add(ns, Ordering::Relaxed);
    }

    /// Record post-group / post-texture shader and RT reload duration (`ns`).
    #[inline]
    pub fn record_gpu_m_post(ns: u64) {
        GPU_M_POST_NS.fetch_add(ns, Ordering::Relaxed);
    }

    /// Record draw conditional-render check and draw dispatch duration (`ns`).
    #[inline]
    pub fn record_gpu_m_draw(ns: u64) {
        GPU_M_DRAW_NS.fetch_add(ns, Ordering::Relaxed);
    }

    /// Record a synchronous `BatchStream::invoke` round-trip duration (`ns`).
    #[inline]
    pub fn record_gal_m_invk(ns: u64) {
        record_gal_m_invk_site(0, ns);
    }

    /// Record a synchronous `BatchStream::invoke_tagged` round-trip duration (`ns`)
    /// attributed to callsite bucket `site` (`0..GAL_INVK_SITE_COUNT`, clamping
    /// out-of-range ids to `0`).
    #[inline]
    pub fn record_gal_m_invk_site(site: u8, ns: u64) {
        GAL_M_INVK_CNT.fetch_add(1, Ordering::Relaxed);
        GAL_M_INVK_NS.fetch_add(ns, Ordering::Relaxed);
        let idx = if usize::from(site) < GAL_INVK_SITE_COUNT {
            usize::from(site)
        } else {
            0
        };
        GAL_INVK_SITE_CNT[idx].fetch_add(1, Ordering::Relaxed);
        GAL_INVK_SITE_NS[idx].fetch_add(ns, Ordering::Relaxed);
    }

    /// Record an `end_render_pass` reason
    /// (`0=rt, 1=buf, 2=cond, 3=comp, 4=batched, 5=mirror, 6=query, 7=tex_up, 8=buf_cp, 9=flush, 10=other, 11=layout`).
    #[inline]
    pub fn record_vk_rpe_reason(reason: u8) {
        match reason {
            0 => VK_RPE_RT.fetch_add(1, Ordering::Relaxed),
            1 => VK_RPE_BUF.fetch_add(1, Ordering::Relaxed),
            2 => VK_RPE_COND.fetch_add(1, Ordering::Relaxed),
            3 => VK_RPE_COMP.fetch_add(1, Ordering::Relaxed),
            4 => VK_RPE_BATCHED.fetch_add(1, Ordering::Relaxed),
            5 => VK_RPE_MIRROR.fetch_add(1, Ordering::Relaxed),
            6 => VK_RPE_QUERY.fetch_add(1, Ordering::Relaxed),
            7 => VK_RPE_TEX_UP.fetch_add(1, Ordering::Relaxed),
            8 => VK_RPE_BUF_CP.fetch_add(1, Ordering::Relaxed),
            9 => VK_RPE_FLUSH.fetch_add(1, Ordering::Relaxed),
            11 => VK_RPE_LAY.fetch_add(1, Ordering::Relaxed),
            _ => VK_RPE_OTHER.fetch_add(1, Ordering::Relaxed),
        };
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
            vk_gpu_busy_ns: VK_GPU_BUSY_NS.load(Ordering::Relaxed),
            vk_rp_begins: VK_RP_BEGINS.load(Ordering::Relaxed),
            vk_rp_ends: VK_RP_ENDS.load(Ordering::Relaxed),
            vk_barriers_all: VK_BARRIERS_ALL.load(Ordering::Relaxed),
            vk_barriers_tex: VK_BARRIERS_TEX.load(Ordering::Relaxed),
            vk_barriers_buf: VK_BARRIERS_BUF.load(Ordering::Relaxed),
            vk_clears_color: VK_CLEARS_COLOR.load(Ordering::Relaxed),
            vk_clears_ds: VK_CLEARS_DS.load(Ordering::Relaxed),
            vk_computes: VK_COMPUTES.load(Ordering::Relaxed),
            vk_img_transfers: VK_IMG_TRANSFERS.load(Ordering::Relaxed),
            vk_wait_ring_ns: VK_WAIT_RING_NS.load(Ordering::Relaxed),
            vk_wait_uab_ns: VK_WAIT_UAB_NS.load(Ordering::Relaxed),
            vk_wait_sub_ns: VK_WAIT_SUB_NS.load(Ordering::Relaxed),
            vk_wait_flush_ns: VK_WAIT_FLUSH_NS.load(Ordering::Relaxed),
            vk_wait_sync_ns: VK_WAIT_SYNC_NS.load(Ordering::Relaxed),
            vk_wait_buf_ns: VK_WAIT_BUF_NS.load(Ordering::Relaxed),
            vk_wait_qry_ns: VK_WAIT_QRY_NS.load(Ordering::Relaxed),
            vk_rpe_rt: VK_RPE_RT.load(Ordering::Relaxed),
            vk_rpe_buf: VK_RPE_BUF.load(Ordering::Relaxed),
            vk_rpe_cond: VK_RPE_COND.load(Ordering::Relaxed),
            vk_rpe_comp: VK_RPE_COMP.load(Ordering::Relaxed),
            vk_rpe_batched: VK_RPE_BATCHED.load(Ordering::Relaxed),
            vk_rpe_mirror: VK_RPE_MIRROR.load(Ordering::Relaxed),
            vk_rpe_query: VK_RPE_QUERY.load(Ordering::Relaxed),
            vk_rpe_tex_up: VK_RPE_TEX_UP.load(Ordering::Relaxed),
            vk_rpe_buf_cp: VK_RPE_BUF_CP.load(Ordering::Relaxed),
            vk_rpe_flush: VK_RPE_FLUSH.load(Ordering::Relaxed),
            vk_rpe_lay: VK_RPE_LAY.load(Ordering::Relaxed),
            vk_rpe_other: VK_RPE_OTHER.load(Ordering::Relaxed),
            vk_rp_fast_clears: VK_RP_FAST_CLEARS.load(Ordering::Relaxed),
            gpu_m_sub1_ns: GPU_M_SUB1_NS.load(Ordering::Relaxed),
            gpu_m_bda_ns: GPU_M_BDA_NS.load(Ordering::Relaxed),
            gpu_m_ssbo_ns: GPU_M_SSBO_NS.load(Ordering::Relaxed),
            gpu_m_post_ns: GPU_M_POST_NS.load(Ordering::Relaxed),
            gpu_m_draw_ns: GPU_M_DRAW_NS.load(Ordering::Relaxed),
            gal_m_invk_cnt: GAL_M_INVK_CNT.load(Ordering::Relaxed),
            gal_m_invk_ns: GAL_M_INVK_NS.load(Ordering::Relaxed),
            gal_invk_site_cnt: std::array::from_fn(|i| {
                GAL_INVK_SITE_CNT[i].load(Ordering::Relaxed)
            }),
            gal_invk_site_ns: std::array::from_fn(|i| GAL_INVK_SITE_NS[i].load(Ordering::Relaxed)),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Serializes tests that hold a global `JitCompileGuard` against tests that
    /// assert `guest_system_tick` advances across a short sleep.
    static JIT_CLOCK_TEST_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

    /// Takes [`JIT_CLOCK_TEST_LOCK`] with a full pause budget, which an earlier
    /// test may have spent within the last second.
    fn lock_clock() -> std::sync::MutexGuard<'static, ()> {
        let lock = JIT_CLOCK_TEST_LOCK
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        JIT_CLOCK_LOCK
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .budget = PauseBudget::new();
        lock
    }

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
        let _lock = lock_clock();
        let a = PerformanceCounter::guest_system_tick();
        std::thread::sleep(std::time::Duration::from_millis(2));
        let b = PerformanceCounter::guest_system_tick();
        assert!(b > a, "guest_system_tick must advance at 19.2 MHz");
    }

    #[test]
    fn jit_compile_burst_guard_tracks_active_and_quiesce_window() {
        let _lock = lock_clock();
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
    fn stuck_jit_pause_resumes_guest_clock_after_cap() {
        let _lock = lock_clock();
        let cap_hits = PerformanceCounter::jit_clock_pause_cap_hits();
        let paused_ns = PerformanceCounter::jit_clock_paused_nanoseconds();
        let guard = PerformanceCounter::enter_jit_compile();
        let frozen = PerformanceCounter::guest_elapsed_nanoseconds();
        std::thread::sleep(std::time::Duration::from_millis(400));
        let resumed = PerformanceCounter::guest_elapsed_nanoseconds();
        assert!(
            resumed - frozen >= 100 * PerformanceCounter::NANOS_PER_MILLISECOND,
            "a pause held for 400 ms must let the clock run again after 250 ms, advanced {} ns",
            resumed - frozen
        );
        // A speed change must account for the capped pause the same way.
        PerformanceCounter::set_speed_multiplier(2.0);
        let rescaled = PerformanceCounter::guest_elapsed_nanoseconds();
        assert!(rescaled >= resumed);
        PerformanceCounter::set_speed_multiplier(1.0);
        let restored = PerformanceCounter::guest_elapsed_nanoseconds();
        assert!(restored >= rescaled);
        drop(guard);
        assert!(
            PerformanceCounter::guest_elapsed_nanoseconds() >= restored,
            "ending a capped pause must not move the clock backwards"
        );
        assert_eq!(
            PerformanceCounter::jit_clock_paused_nanoseconds() - paused_ns,
            MAX_JIT_PAUSE_NS
        );
        assert_eq!(PerformanceCounter::jit_clock_pause_cap_hits(), cap_hits + 1);
    }

    #[test]
    fn exhausted_pause_budget_leaves_guest_clock_running() {
        let _lock = lock_clock();
        JIT_CLOCK_LOCK
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .budget
            .charge(
                PerformanceCounter::elapsed_nanoseconds(),
                JIT_PAUSE_BUDGET_NS,
            );
        let guard = PerformanceCounter::enter_jit_compile();
        let before = PerformanceCounter::guest_elapsed_nanoseconds();
        std::thread::sleep(std::time::Duration::from_millis(5));
        assert!(PerformanceCounter::guest_elapsed_nanoseconds() > before);
        drop(guard);
    }

    #[test]
    fn pause_budget_limits_freeze_per_sliding_window() {
        const MS: u64 = PerformanceCounter::NANOS_PER_MILLISECOND;
        let mut budget = PauseBudget::new();
        assert_eq!(budget.allowance(0), MAX_JIT_PAUSE_NS);

        budget.charge(250 * MS, 250 * MS);
        assert_eq!(budget.allowance(260 * MS), 250 * MS);
        budget.charge(460 * MS, 200 * MS);
        assert_eq!(budget.allowance(470 * MS), 50 * MS);
        budget.charge(520 * MS, 50 * MS);
        assert_eq!(budget.allowance(530 * MS), 0);

        // Each pause is given back once it is a full window in the past.
        assert_eq!(budget.allowance(1_249 * MS), 0);
        assert_eq!(budget.allowance(1_260 * MS), 250 * MS);
        assert_eq!(budget.allowance(1_530 * MS), 250 * MS);
        assert!(budget.recent.is_empty());
        assert_eq!(budget.frozen_ns, 0);

        // Thousands of short compiles share entries.
        for i in 0..10_000u64 {
            budget.charge(2_000 * MS + i * 50_000, 10_000);
        }
        assert_eq!(budget.recent.len(), 50);
        assert_eq!(budget.allowance(2_500 * MS), 250 * MS);
        assert_eq!(budget.frozen_ns, 100 * MS);
    }

    #[test]
    fn concurrent_clock_readers_progress_under_pause_churn() {
        let _lock = lock_clock();
        let stop = std::sync::atomic::AtomicBool::new(false);
        std::thread::scope(|scope| {
            let writers: Vec<_> = (0..2)
                .map(|_| {
                    scope.spawn(|| {
                        while !stop.load(Ordering::Relaxed) {
                            drop(PerformanceCounter::enter_jit_compile());
                        }
                    })
                })
                .collect();
            let readers: Vec<_> = (0..4)
                .map(|_| {
                    scope.spawn(|| {
                        let mut last = 0;
                        for _ in 0..20_000 {
                            let now = PerformanceCounter::guest_elapsed_nanoseconds();
                            assert!(now >= last, "guest clock went backwards: {last} -> {now}");
                            last = now;
                        }
                    })
                })
                .collect();
            // A reader that failed must not leave the writers running.
            let mut joined = Ok(());
            for reader in readers {
                let result = reader.join();
                joined = joined.and(result);
            }
            stop.store(true, Ordering::Relaxed);
            for writer in writers {
                writer.join().expect("writer thread");
            }
            joined.expect("reader thread");
        });
        assert_eq!(PerformanceCounter::active_jit_compiles(), 0);
    }

    #[test]
    fn speed_multiplier_scales_guest_clock_monotonically() {
        let _lock = lock_clock();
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

    #[test]
    fn ticks_from_nanoseconds_switch2_and_switch1_exact() {
        let ref_ticks = |ns: u64, freq: u64| -> u64 {
            u64::try_from(
                u128::from(ns).saturating_mul(u128::from(freq))
                    / u128::from(PerformanceCounter::NANOS_PER_SECOND),
            )
            .unwrap_or(u64::MAX)
        };

        let samples: &[u64] = &[
            0,
            1,
            31,
            32,
            33,
            52,
            53,
            63,
            64,
            624,
            625,
            626,
            1_000,
            1_000_000,
            16_666_667,
            1_000_000_000,
            1_000_000_000_000,
            (1u64 << 53) - 1,
            (1u64 << 62) + 123_456_789,
            u64::MAX - 624,
            u64::MAX - 31,
            u64::MAX - 1,
            u64::MAX,
        ];

        for &ns in samples {
            assert_eq!(
                PerformanceCounter::ticks_from_nanoseconds(ns, SWITCH2_CNTFRQ_HZ),
                ns >> 5,
                "Switch 2 fast shift for ns={ns}"
            );
            assert_eq!(
                PerformanceCounter::ticks_from_nanoseconds(ns, SWITCH2_CNTFRQ_HZ),
                ref_ticks(ns, SWITCH2_CNTFRQ_HZ),
                "Switch 2 exactness vs u128 for ns={ns}"
            );
            assert_eq!(
                PerformanceCounter::ticks_from_nanoseconds(ns, SWITCH_CNTFRQ_HZ),
                ref_ticks(ns, SWITCH_CNTFRQ_HZ),
                "Switch 1 exactness vs u128 for ns={ns}"
            );
            assert_eq!(
                PerformanceCounter::ticks_from_nanoseconds(ns, 24_000_000),
                ref_ticks(ns, 24_000_000),
                "generic frequency fallback for ns={ns}"
            );
        }

        // Exhaustively verify all remainders modulo 625 around 0, 1s, and u64::MAX.
        for base in [0u64, 1_000_000_000, u64::MAX - 1024] {
            for off in 0..=625u64 {
                let ns = base + off;
                assert_eq!(
                    PerformanceCounter::ticks_from_nanoseconds(ns, SWITCH2_CNTFRQ_HZ),
                    ref_ticks(ns, SWITCH2_CNTFRQ_HZ)
                );
                assert_eq!(
                    PerformanceCounter::ticks_from_nanoseconds(ns, SWITCH_CNTFRQ_HZ),
                    ref_ticks(ns, SWITCH_CNTFRQ_HZ)
                );
            }
        }
    }
}
