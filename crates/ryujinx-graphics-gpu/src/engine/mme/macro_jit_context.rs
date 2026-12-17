// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! JIT macro execution context.
//!
//! Holds the argument FIFO and provides helper methods for JIT-compiled
//! macro programs to read parameters and access device state.

use std::collections::VecDeque;

use ryujinx_graphics_device::IDeviceState;
use tracing::warn;

use super::FifoWord;

/// Context shared across JIT-compiled macro invocations.
///
/// The FIFO holds arguments passed from the GPU command stream that
/// the macro program consumes via [`fetch_param`](Self::fetch_param).
pub struct MacroJitContext {
    /// Arguments FIFO.
    pub fifo: VecDeque<FifoWord>,
}

impl MacroJitContext {
    /// Creates a new context with an empty FIFO.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            fifo: VecDeque::new(),
        }
    }

    /// Dequeues the next argument from the FIFO.
    ///
    /// Returns `0` with a warning if the FIFO is empty.
    pub fn fetch_param(&mut self) -> i32 {
        if let Some(value) = self.fifo.pop_front() {
            value.word
        } else {
            warn!("Macro attempted to fetch an inexistent argument.");
            0
        }
    }

    /// Reads a GPU register from device state.
    pub fn read(state: &dyn IDeviceState, reg: i32) -> i32 {
        state.read(reg * 4)
    }

    /// Writes a value to a GPU register via device state.
    pub fn send(value: i32, state: &mut dyn IDeviceState, meth_addr: i32) {
        state.write(meth_addr * 4, value);
    }
}

impl Default for MacroJitContext {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Minimal device state mock for testing.
    struct MockState {
        regs: [i32; 16],
    }

    impl MockState {
        fn new() -> Self {
            Self { regs: [0; 16] }
        }
    }

    impl IDeviceState for MockState {
        fn read(&self, offset: i32) -> i32 {
            self.regs[(offset / 4) as usize]
        }

        fn write(&mut self, offset: i32, value: i32) {
            self.regs[(offset / 4) as usize] = value;
        }
    }

    #[test]
    fn fetch_param_returns_queued_word() {
        let mut ctx = MacroJitContext::new();
        ctx.fifo.push_back(FifoWord::new(0, 42));
        ctx.fifo.push_back(FifoWord::new(0, 99));
        assert_eq!(ctx.fetch_param(), 42);
        assert_eq!(ctx.fetch_param(), 99);
    }

    #[test]
    fn fetch_param_empty_returns_zero() {
        let mut ctx = MacroJitContext::new();
        assert_eq!(ctx.fetch_param(), 0);
    }

    #[test]
    fn read_multiplies_reg_by_4() {
        let mut state = MockState::new();
        state.regs[3] = 0xBEEF;
        assert_eq!(MacroJitContext::read(&state, 3), 0xBEEF);
    }

    #[test]
    fn send_writes_to_state() {
        let mut state = MockState::new();
        MacroJitContext::send(0xCAFE, &mut state, 5);
        assert_eq!(state.regs[5], 0xCAFE);
    }
}
