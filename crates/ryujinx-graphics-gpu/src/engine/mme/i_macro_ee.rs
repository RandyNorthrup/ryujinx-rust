// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! Macro Execution Engine interface.

use std::collections::VecDeque;

use ryujinx_graphics_device::IDeviceState;

use super::FifoWord;

/// Macro Execution Engine interface.
///
/// Implementations execute GPU macro programs that manipulate device state.
///
/// `Send + Sync` because the engine lives inside the per-channel
/// `GPFifoClass`, which is shared with the GPU thread through
/// `Arc<GpuChannel>` (C# has no such bound; its objects are free-threaded).
pub trait IMacroEE: Send + Sync {
    /// Returns a mutable reference to the arguments FIFO.
    fn fifo_mut(&mut self) -> &mut VecDeque<FifoWord>;

    /// Executes GPU macro code.
    ///
    /// * `code` - Macro instructions to execute.
    /// * `state` - GPU device state for register reads/writes.
    /// * `arg0` - First argument passed to the macro.
    fn execute(&mut self, code: &[i32], state: &mut dyn IDeviceState, arg0: i32);
}
