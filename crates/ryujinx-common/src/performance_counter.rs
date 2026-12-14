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

/// Number of guest threads currently inside foreground Tier-0 JIT compilation.
static ACTIVE_JIT_COMPILES: AtomicU32 = AtomicU32::new(0);

/// Monotonic count of foreground Tier-0 JIT compilations started or completed.
static JIT_COMPILE_COUNT: AtomicU64 = AtomicU64::new(0);

/// Cumulative host nanoseconds spent inside foreground Tier-0 JIT compilation.
static JIT_COMPILE_TOTAL_NS: AtomicU64 = AtomicU64::new(0);

/// Timestamp (nanoseconds since [`EPOCH`]) when the most recent foreground
/// Tier-0 JIT compile completed (`0` if none has completed yet).
static LAST_JIT_COMPILE_NS: AtomicU64 = AtomicU64::new(0);

/// Lock-free RAII guard tracking an active foreground Tier-0 JIT compilation.
///
/// Allows host pacing timers (such as the display VSync compositor) to avoid
/// advancing extra frames while a guest thread is momentarily stalled inside
/// host code generation rather than executing guest instructions.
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
        ACTIVE_JIT_COMPILES.fetch_sub(1, Ordering::Release);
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

    /// Unified monotonic 19.2 MHz Switch system counter shared by both
    /// `MRS CNTPCT_EL0`/`CNTVCT_EL0` and `svcGetSystemTick`.
    #[must_use]
    pub fn guest_system_tick() -> u64 {
        let ns = u128::from(Self::elapsed_nanoseconds());
        u64::try_from(ns.saturating_mul(SWITCH_CNTFRQ_HZ) / u128::from(Self::NANOS_PER_SECOND))
            .unwrap_or(u64::MAX)
    }

    /// Mark the calling thread as executing foreground Tier-0 JIT compilation.
    ///
    /// Uses lock-free atomic operations with zero mutex contention.
    #[must_use]
    pub fn enter_jit_compile() -> JitCompileGuard {
        let start_ns = Self::elapsed_nanoseconds();
        ACTIVE_JIT_COMPILES.fetch_add(1, Ordering::Relaxed);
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
        let a = PerformanceCounter::guest_system_tick();
        std::thread::sleep(std::time::Duration::from_millis(2));
        let b = PerformanceCounter::guest_system_tick();
        assert!(b > a, "guest_system_tick must advance at 19.2 MHz");
    }

    #[test]
    fn jit_compile_burst_guard_tracks_active_and_quiesce_window() {
        let before = PerformanceCounter::jit_compile_count();
        let guard = PerformanceCounter::enter_jit_compile();
        assert!(PerformanceCounter::active_jit_compiles() >= 1);
        assert!(PerformanceCounter::jit_compile_count() > before);
        assert!(PerformanceCounter::is_jit_compile_burst_active(0));
        drop(guard);
        assert_eq!(PerformanceCounter::active_jit_compiles(), 0);
        assert!(PerformanceCounter::jit_compile_count() >= before + 2);
        assert!(PerformanceCounter::is_jit_compile_burst_active(
            PerformanceCounter::NANOS_PER_SECOND
        ));
        std::thread::sleep(std::time::Duration::from_millis(5));
        assert!(!PerformanceCounter::is_jit_compile_burst_active(1_000_000));
    }
}
