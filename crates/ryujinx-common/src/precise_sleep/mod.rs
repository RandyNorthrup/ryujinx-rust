// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! Precise sleep functionality for timing-critical code.
//!
//! Corresponds to C# `Ryujinx.Common.PreciseSleep`.
//!
//! Provides platform-aware high-resolution sleeping using nanosleep on Unix
//! and spin-waiting on Windows.

use std::time::{Duration, Instant};

/// Sleep for `duration` with high precision.
///
/// On Unix, uses `nanosleep(2)`.  Falls back to spin-wait for sub-millisecond
/// durations on platforms where the OS timer resolution is too coarse.
pub fn precise_sleep(duration: Duration) {
    if duration.is_zero() {
        return;
    }

    let deadline = Instant::now() + duration;

    // Use OS sleep for the bulk of the wait, leaving a small margin for spin.
    let spin_margin = Duration::from_micros(100);
    if let Some(sleep_dur) = duration.checked_sub(spin_margin) {
        std::thread::sleep(sleep_dur);
    }

    // Spin for the remainder.
    while Instant::now() < deadline {
        std::hint::spin_loop();
    }
}

/// Sleep until a specific `Instant` deadline with high precision.
pub fn precise_sleep_until(deadline: Instant) {
    let now = Instant::now();
    if deadline > now {
        precise_sleep(deadline - now);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn precise_sleep_zero() {
        let start = Instant::now();
        precise_sleep(Duration::ZERO);
        assert!(start.elapsed() < Duration::from_millis(5));
    }

    #[test]
    fn precise_sleep_short() {
        let target = Duration::from_millis(10);
        let start = Instant::now();
        precise_sleep(target);
        let elapsed = start.elapsed();
        // Should be at least the target (minus a tiny tolerance)
        assert!(
            elapsed >= target.saturating_sub(Duration::from_millis(1)),
            "elapsed {elapsed:?} < target {target:?}"
        );
    }
}
