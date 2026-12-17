// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! Signal callback types for memory tracking.

/// Callback invoked when a tracked region is accessed (read or write).
///
/// Parameters: `(address, size)`.
///
/// Corresponds to C# `RegionSignal`.
pub type RegionSignal = Box<dyn Fn(u64, u64) + Send + Sync>;

/// Callback invoked on a precise memory access.
///
/// Parameters: `(address, size, write)`.
/// Returns `true` if the precise action handled the event (skipping normal signal).
///
/// Corresponds to C# `PreciseRegionSignal`.
pub type PreciseRegionSignal = Box<dyn Fn(u64, u64, bool) -> bool + Send + Sync>;

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Arc;
    use std::sync::atomic::{AtomicU64, Ordering};

    #[test]
    fn region_signal_invocation() {
        let counter = Arc::new(AtomicU64::new(0));
        let c = counter.clone();
        let signal: RegionSignal = Box::new(move |addr, size| {
            c.store(addr + size, Ordering::Relaxed);
        });
        signal(0x1000, 0x100);
        assert_eq!(counter.load(Ordering::Relaxed), 0x1100);
    }

    #[test]
    fn precise_signal_returns_bool() {
        let signal: PreciseRegionSignal = Box::new(|_addr, _size, write| write);
        assert!(signal(0, 0, true));
        assert!(!signal(0, 0, false));
    }
}
