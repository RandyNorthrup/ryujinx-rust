// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! Guest CPU register context for a thread (`AArch64`). Mirrors the
//! kernel-visible parts of C# `KThread`'s `IExecutionContext`/`ThreadContext`.
//!
//! The kernel sets this up at thread creation (entry point, argument, stack);
//! the JIT reads and writes it while executing the thread (Phase 6).

/// Number of general-purpose registers (`X0`..`X30`).
pub const GPR_COUNT: usize = 31;
/// Number of SIMD/FP registers (`V0`..`V31`).
pub const VREG_COUNT: usize = 32;

/// A thread's `AArch64` register state.
#[derive(Debug, Clone)]
pub struct KThreadContext {
    /// General-purpose registers `X0`..`X30`.
    pub gpr: [u64; GPR_COUNT],
    /// Stack pointer.
    pub sp: u64,
    /// Program counter.
    pub pc: u64,
    /// Processor state (NZCV + control bits).
    pub pstate: u32,
    /// Floating-point control register.
    pub fpcr: u32,
    /// Floating-point status register.
    pub fpsr: u32,
    /// Thread pointer (`TPIDR_EL0`).
    pub tpidr_el0: u64,
    /// Read-only thread pointer (`TPIDRRO_EL0`).
    pub tpidr_ro_el0: u64,
    /// SIMD/FP registers `V0`..`V31`.
    pub vregs: [u128; VREG_COUNT],
}

impl KThreadContext {
    /// Builds the initial context for a new thread: `X0 = argument`, `SP =
    /// stack_top`, `PC = entrypoint`.
    #[must_use]
    pub const fn new(entrypoint: u64, argument: u64, stack_top: u64) -> Self {
        let mut gpr = [0u64; GPR_COUNT];
        gpr[0] = argument;
        Self {
            gpr,
            sp: stack_top,
            pc: entrypoint,
            pstate: 0,
            fpcr: 0,
            fpsr: 0,
            tpidr_el0: 0,
            tpidr_ro_el0: 0,
            vregs: [0u128; VREG_COUNT],
        }
    }

    /// Reads general-purpose register `index` (`X31`/out-of-range reads as 0).
    #[must_use]
    pub fn x(&self, index: usize) -> u64 {
        self.gpr.get(index).copied().unwrap_or(0)
    }

    /// Writes general-purpose register `index` (`X31`/out-of-range is ignored).
    pub fn set_x(&mut self, index: usize, value: u64) {
        if let Some(reg) = self.gpr.get_mut(index) {
            *reg = value;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::KThreadContext;

    #[test]
    fn initial_context_sets_entry_arg_stack() {
        let ctx = KThreadContext::new(0x8000_0000, 0x42, 0x9000_0000);
        assert_eq!(ctx.pc, 0x8000_0000);
        assert_eq!(ctx.x(0), 0x42); // argument in X0
        assert_eq!(ctx.sp, 0x9000_0000);
        assert_eq!(ctx.x(31), 0); // XZR / out of range
    }

    #[test]
    fn register_read_write() {
        let mut ctx = KThreadContext::new(0, 0, 0);
        ctx.set_x(5, 0xDEAD);
        assert_eq!(ctx.x(5), 0xDEAD);
        ctx.set_x(31, 1); // ignored
        assert_eq!(ctx.x(31), 0);
    }
}
