// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! CPU cycle counter trait.
//!
//! Mirrors the C# `ICounter` interface. Implementations supply a
//! hardware or virtual timer that the emulated CPU can query through
//! `CNTPCT_EL0` and `CNTFRQ_EL0`.

/// CPU counter providing a frequency and a monotonic counter value.
pub trait Counter {
    /// Counter frequency in Hertz.
    fn frequency(&self) -> u64;

    /// Current counter value (monotonically increasing).
    fn counter(&self) -> u64;
}
