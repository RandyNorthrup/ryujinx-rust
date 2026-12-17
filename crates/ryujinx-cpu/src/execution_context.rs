// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! CPU execution context trait.
//!
//! Mirrors the C# `IExecutionContext` interface. Provides access to CPU
//! register state, SIMD registers, system registers, and execution control
//! for a single guest thread.

use armeilleure::state::V128;

/// CPU register state and execution control for a single guest thread.
///
/// Each thread executing guest code has its own `ExecutionContext` that
/// stores the full register file and controls execution flow.
pub trait ExecutionContext: Send {
    /// Current Program Counter.
    ///
    /// In some implementations this may not point to the last executed
    /// instruction while the thread is running.
    fn pc(&self) -> u64;

    /// Thread ID Register (EL0) -- read/write.
    fn tpidr_el0(&self) -> i64;
    /// Set the Thread ID Register (EL0).
    fn set_tpidr_el0(&mut self, value: i64);

    /// Thread ID Register (read-only) (EL0).
    fn tpidr_ro_el0(&self) -> i64;
    /// Set the read-only Thread ID Register (EL0).
    fn set_tpidr_ro_el0(&mut self, value: i64);

    /// Processor State Register (PSTATE).
    fn pstate(&self) -> u32;
    /// Set the Processor State Register.
    fn set_pstate(&mut self, value: u32);

    /// Floating-point Control Register.
    fn fpcr(&self) -> u32;
    /// Set the Floating-point Control Register.
    fn set_fpcr(&mut self, value: u32);

    /// Floating-point Status Register.
    fn fpsr(&self) -> u32;
    /// Set the Floating-point Status Register.
    fn set_fpsr(&mut self, value: u32);

    /// Combined Floating-point Status and Control Register (`AArch32` FPSCR).
    fn fpscr(&self) -> u32 {
        self.fpsr() | self.fpcr()
    }

    /// Whether the context is executing `AArch32` code.
    fn is_aarch32(&self) -> bool;
    /// Set whether the context is executing `AArch32` code.
    fn set_is_aarch32(&mut self, value: bool);

    /// Thread UID.
    fn thread_uid(&self) -> u64;
    /// Set the Thread UID.
    fn set_thread_uid(&mut self, value: u64);

    /// Whether the CPU is currently running guest code.
    fn running(&self) -> bool;

    /// Get the value of a general purpose register (X0-X30, X31=SP).
    fn get_x(&self, index: usize) -> u64;
    /// Set the value of a general purpose register (X0-X30, X31=SP).
    fn set_x(&mut self, index: usize, value: u64);

    /// Get the value of a SIMD/FP register (V0-V31).
    fn get_v(&self, index: usize) -> V128;
    /// Set the value of a SIMD/FP register (V0-V31).
    fn set_v(&mut self, index: usize, value: V128);

    /// Request the thread to pause and invoke the interrupt callback.
    fn request_interrupt(&self);

    /// Request the thread to stop running guest code permanently.
    fn stop_running(&self);

    /// Request the thread to enter single-step debug mode.
    fn request_debug_step(&self);

    /// Debug Program Counter (only valid when thread is stopped for debugging).
    fn debug_pc(&self) -> u64;
    /// Set the debug Program Counter.
    fn set_debug_pc(&mut self, value: u64);
}
