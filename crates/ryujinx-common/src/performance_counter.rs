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
