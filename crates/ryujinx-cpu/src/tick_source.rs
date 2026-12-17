// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! Tick source trait and default stopwatch-based implementation.
//!
//! Mirrors the C# `ITickSource` interface and `TickSource` class.
//! Provides a timer abstraction for the emulated CPU's system counter
//! (`CNTPCT_EL0` / `CNTFRQ_EL0`).

use std::sync::atomic::{AtomicI64, Ordering};
use std::time::Instant;

/// Default tick scalar representing real-time (100%).
pub const REALITY_TICK_SCALAR: i64 = 100;

/// Timer / counter source for the emulated CPU.
///
/// Extends the armeilleure `Counter` trait with pause/resume support
/// and a configurable clock scalar.
pub trait TickSource: armeilleure::state::Counter + Send + Sync {
    /// Time elapsed since creation, as a [`std::time::Duration`].
    fn elapsed_time(&self) -> std::time::Duration;

    /// Clock tick scalar in percent (100 = real-time, 200 = 2x, etc.).
    fn tick_scalar(&self) -> i64;

    /// Set the clock tick scalar.
    fn set_tick_scalar(&mut self, value: i64);

    /// Elapsed time in fractional seconds.
    fn elapsed_seconds(&self) -> f64;

    /// Pause the counter.
    fn suspend(&mut self);

    /// Resume the counter after a [`suspend`](TickSource::suspend) call.
    fn resume(&mut self);
}

/// Default [`TickSource`] implementation backed by [`Instant`].
pub struct DefaultTickSource {
    frequency: u64,
    tick_scalar: AtomicI64,
    /// Accumulated elapsed ticks (in host units), scaled by scalar.
    accum_ticks: i64,
    /// Last raw reading from the clock.
    last_raw: Instant,
    /// Whether the clock is currently suspended.
    suspended: bool,
}

impl DefaultTickSource {
    /// Create a new tick source with the given guest frequency.
    #[must_use]
    pub fn new(frequency: u64) -> Self {
        Self {
            frequency,
            tick_scalar: AtomicI64::new(REALITY_TICK_SCALAR),
            accum_ticks: 0,
            last_raw: Instant::now(),
            suspended: false,
        }
    }

    /// Current scaled elapsed nanoseconds, combining `accum_ticks` with live
    /// time since `last_raw` when not suspended.
    fn current_nanos(&self) -> u64 {
        let mut total = i128::from(self.accum_ticks);
        if !self.suspended {
            let delta = self.last_raw.elapsed().as_nanos();
            let scalar = i128::from(self.tick_scalar.load(Ordering::Relaxed));
            total += i128::try_from(delta).unwrap_or(i128::MAX) * scalar / 100;
        }
        u64::try_from(total.max(0)).unwrap_or(u64::MAX)
    }

    /// Internal: update accumulated ticks from wall clock.
    fn update_ticks(&mut self) -> i64 {
        if self.suspended {
            return self.accum_ticks;
        }
        let now = Instant::now();
        let delta_nanos = now.duration_since(self.last_raw).as_nanos() as i64;
        let scalar = self.tick_scalar.load(Ordering::Relaxed);
        self.accum_ticks += delta_nanos * scalar / 100;
        self.last_raw = now;
        self.accum_ticks
    }
}

impl armeilleure::state::Counter for DefaultTickSource {
    fn frequency(&self) -> u64 {
        self.frequency
    }

    fn counter(&self) -> u64 {
        // counter = elapsed_seconds * frequency
        //         = nanos * freq / 1_000_000_000
        let nanos = u128::from(self.current_nanos());
        #[allow(clippy::cast_possible_truncation)]
        {
            (nanos * u128::from(self.frequency) / 1_000_000_000) as u64
        }
    }
}

impl TickSource for DefaultTickSource {
    fn elapsed_time(&self) -> std::time::Duration {
        std::time::Duration::from_nanos(self.current_nanos())
    }

    fn tick_scalar(&self) -> i64 {
        self.tick_scalar.load(Ordering::Relaxed)
    }

    fn set_tick_scalar(&mut self, value: i64) {
        // Flush accumulated time before changing the scalar.
        self.update_ticks();
        self.tick_scalar.store(value, Ordering::Relaxed);
    }

    fn elapsed_seconds(&self) -> f64 {
        #[allow(clippy::cast_precision_loss)]
        {
            self.current_nanos() as f64 / 1_000_000_000.0
        }
    }

    fn suspend(&mut self) {
        if !self.suspended {
            self.update_ticks();
            self.suspended = true;
        }
    }

    fn resume(&mut self) {
        if self.suspended {
            self.last_raw = Instant::now();
            self.suspended = false;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use armeilleure::state::Counter;

    #[test]
    fn initial_state() {
        let ts = DefaultTickSource::new(19_200_000);
        assert_eq!(ts.frequency(), 19_200_000);
        assert_eq!(ts.tick_scalar(), REALITY_TICK_SCALAR);
    }

    #[test]
    fn suspend_resume() {
        let mut ts = DefaultTickSource::new(1_000_000);
        ts.suspend();
        let c1 = ts.counter();
        // While suspended, counter should not advance.
        let c2 = ts.counter();
        assert_eq!(c1, c2);
        ts.resume();
    }

    #[test]
    fn scalar_change() {
        let mut ts = DefaultTickSource::new(1_000_000);
        ts.set_tick_scalar(200);
        assert_eq!(ts.tick_scalar(), 200);
    }
}
