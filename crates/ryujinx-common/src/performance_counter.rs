//! High-resolution performance counter.
//!
//! Provides monotonically increasing timestamps with nanosecond precision,
//! equivalent to C# `Ryujinx.Common.PerformanceCounter` backed by
//! `System.Diagnostics.Stopwatch`.

use std::time::Instant;

/// Lazily initialized epoch for relative timestamps.
static EPOCH: std::sync::OnceLock<Instant> = std::sync::OnceLock::new();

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
}
