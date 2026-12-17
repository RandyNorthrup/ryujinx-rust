// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! Thread context trait.
//!
//! Defines the interface for accessing thread execution state.
//!
//! Corresponds to C# `Ryujinx.Horizon.Common.IThreadContext`.

/// Provides access to thread execution state.
///
/// Implementors expose the running state, TLS address, and general
/// purpose register values of a thread.
pub trait ThreadContext: Send + Sync {
    /// Whether the thread is currently running.
    fn running(&self) -> bool;

    /// Thread-local storage address for this thread.
    fn tls_address(&self) -> u64;

    /// Read a general purpose register by index (X0..X30).
    fn get_x(&self, index: usize) -> u64;
}

#[cfg(test)]
mod tests {
    use super::*;

    struct MockThread {
        running: bool,
        tls: u64,
        regs: [u64; 31],
    }

    impl ThreadContext for MockThread {
        fn running(&self) -> bool {
            self.running
        }

        fn tls_address(&self) -> u64 {
            self.tls
        }

        fn get_x(&self, index: usize) -> u64 {
            self.regs[index]
        }
    }

    #[test]
    fn mock_thread_context() {
        let mut regs = [0u64; 31];
        regs[0] = 42;
        regs[1] = 100;

        let ctx = MockThread {
            running: true,
            tls: 0xFF00_0000,
            regs,
        };

        assert!(ctx.running());
        assert_eq!(ctx.tls_address(), 0xFF00_0000);
        assert_eq!(ctx.get_x(0), 42);
        assert_eq!(ctx.get_x(1), 100);
    }

    #[test]
    fn trait_is_object_safe() {
        fn _accepts(_ctx: &dyn ThreadContext) {}
    }

    #[test]
    fn all_31_registers() {
        let mut regs = [0u64; 31];
        for (i, reg) in regs.iter_mut().enumerate() {
            *reg = (i as u64) * 11;
        }
        let ctx = MockThread {
            running: false,
            tls: 0,
            regs,
        };
        for i in 0..31 {
            assert_eq!(ctx.get_x(i), (i as u64) * 11, "register X{i}");
        }
    }

    #[test]
    fn non_running_thread() {
        let ctx = MockThread {
            running: false,
            tls: 0,
            regs: [0; 31],
        };
        assert!(!ctx.running());
    }

    #[test]
    fn dyn_dispatch() {
        let ctx = MockThread {
            running: true,
            tls: 0x1000,
            regs: [0; 31],
        };
        let dyn_ctx: &dyn ThreadContext = &ctx;
        assert!(dyn_ctx.running());
        assert_eq!(dyn_ctx.tls_address(), 0x1000);
    }

    #[test]
    #[should_panic(expected = "index out of bounds")]
    fn get_x_out_of_bounds() {
        let ctx = MockThread {
            running: false,
            tls: 0,
            regs: [0; 31],
        };
        let _ = ctx.get_x(31); // index 31 is out of bounds for [u64; 31]
    }
}
