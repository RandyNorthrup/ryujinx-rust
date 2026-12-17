// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! Thread scheduling state. Mirrors C# `ThreadSchedState`.
//!
//! The low 4 bits hold the run state (none/paused/running/termination-pending);
//! the high bits hold pause flags (process/thread/debug/backtrace/kernel-init).
//! A thread is runnable only when its full state equals `RUNNING` (no pause
//! flags set and the low bits == running).

/// Packed thread scheduling state (run state + pause flags).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct ThreadSchedState(u16);

impl ThreadSchedState {
    /// Mask of the low (run-state) bits.
    pub const LOW_MASK: u16 = 0xf;
    /// Mask of the high (pause-flag) bits.
    pub const HIGH_MASK: u16 = 0xfff0;
    /// Mask of the force-pause flags.
    pub const FORCE_PAUSE_MASK: u16 = 0x1f0;

    /// Paused because the process is paused.
    pub const PROCESS_PAUSE_FLAG: u16 = 1 << 4;
    /// Paused because the thread is paused.
    pub const THREAD_PAUSE_FLAG: u16 = 1 << 5;
    /// Paused for process debugging.
    pub const PROCESS_DEBUG_PAUSE_FLAG: u16 = 1 << 6;
    /// Paused for a backtrace.
    pub const BACKTRACE_PAUSE_FLAG: u16 = 1 << 7;
    /// Paused during kernel init.
    pub const KERNEL_INIT_PAUSE_FLAG: u16 = 1 << 8;

    // Run states (low bits).
    /// Not scheduled.
    pub const NONE: Self = Self(0);
    /// Paused.
    pub const PAUSED: Self = Self(1);
    /// Runnable/running.
    pub const RUNNING: Self = Self(2);
    /// Termination requested.
    pub const TERMINATION_PENDING: Self = Self(3);

    /// Builds a state from a raw value.
    #[must_use]
    pub const fn from_bits(bits: u16) -> Self {
        Self(bits)
    }

    /// The raw value.
    #[must_use]
    pub const fn bits(self) -> u16 {
        self.0
    }

    /// The low (run-state) bits.
    #[must_use]
    pub const fn low(self) -> u16 {
        self.0 & Self::LOW_MASK
    }

    /// The high (pause-flag) bits.
    #[must_use]
    pub const fn high(self) -> u16 {
        self.0 & Self::HIGH_MASK
    }

    /// `true` if the thread is runnable (running, with no pause flags set).
    #[must_use]
    pub const fn is_runnable(self) -> bool {
        self.0 == Self::RUNNING.0
    }
}
