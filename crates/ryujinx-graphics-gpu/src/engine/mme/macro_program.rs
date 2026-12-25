// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! GPU macro program wrapper.
//!
//! Corresponds to C# `Ryujinx.Graphics.Gpu.Engine.MME.Macro`.
//!
//! Each macro slot holds a code position and a lazily-created execution
//! engine (interpreter, JIT, or HLE).  The FIFO class loads code and
//! start addresses, then triggers execution through [`Macro::start_execution`]
//! and [`Macro::execute`].

use ryujinx_graphics_device::IDeviceState;
use ryujinx_graphics_gal::Capabilities;

use super::macro_hle_table::{try_get_ampere_macro_hle_function, try_get_macro_hle_function};
use super::{FifoWord, IMacroEE, MacroHleFunctionName, MacroInterpreter};

/// GPU macro program slot.
///
/// Wraps a code position and execution engine.  On first call the engine
/// is lazily selected based on HLE table / JIT / interpreter config.
pub struct Macro {
    /// Word offset into the macro code array.
    position: usize,
    /// Lazy execution engine.
    execution_engine: Option<Box<dyn IMacroEE>>,
    /// Whether execution is pending (start was called but execute hasn't run).
    execution_pending: bool,
    /// First argument for the pending execution.
    argument: i32,
    /// GPU virtual address of the first argument word (or `u64::MAX` for host CBs).
    argument_gpu_va: u64,
    /// Detected HLE function name (if any).
    hle_function: MacroHleFunctionName,
}

impl Macro {
    /// Creates a new macro slot at the given code position.
    #[must_use]
    pub fn new(position: i32) -> Self {
        Self {
            position: position as usize,
            execution_engine: None,
            execution_pending: false,
            argument: 0,
            argument_gpu_va: u64::MAX,
            hle_function: MacroHleFunctionName::None,
        }
    }

    /// Returns the code start position (word offset).
    #[must_use]
    pub const fn position(&self) -> usize {
        self.position
    }

    /// Sets the first argument and marks execution pending.
    ///
    /// The execution engine is lazily created on first call.
    /// Currently only the interpreter engine is available; HLE and JIT
    /// engines will be added when their dependencies are ported.
    pub fn start_execution(
        &mut self,
        capabilities: &Capabilities,
        enable_macro_hle: bool,
        code: &[i32],
        argument: i32,
    ) -> MacroStartResult {
        self.start_execution_with_arch(capabilities, enable_macro_hle, false, code, argument)
    }

    /// Ensures the macro's HLE function and execution engine are initialized,
    /// returning any `SkipFlush` hint required BEFORE fetching the next GPFIFO
    /// entry holding the macro's arguments (e.g. Ampere `SetComputeIndirectGrid`
    /// where `arg0` itself lives in the 12-byte GPU-written indirect buffer).
    pub fn peek_skip_flush_with_arch(
        &mut self,
        capabilities: &Capabilities,
        enable_macro_hle: bool,
        is_ampere: bool,
        code: &[i32],
    ) -> MacroStartResult {
        if self.execution_engine.is_none() {
            if enable_macro_hle {
                let matched = if is_ampere {
                    let word_start = self.position.saturating_mul(3);
                    code.get(word_start..)
                        .and_then(|slice| try_get_ampere_macro_hle_function(slice, capabilities))
                } else {
                    code.get(self.position..)
                        .and_then(|slice| try_get_macro_hle_function(slice, capabilities))
                };
                if let Some(name) = matched {
                    self.hle_function = name;
                }
            }
            self.execution_engine = Some(Box::new(MacroInterpreter::new()));
        }
        match self.hle_function {
            MacroHleFunctionName::SetComputeIndirectGrid => MacroStartResult::SkipFlush(1),
            _ => MacroStartResult::None,
        }
    }

    /// Like [`Self::start_execution`], selecting Maxwell `MMEv1` or Ampere `MMEv2`
    /// HLE hash matching based on `is_ampere`.
    pub fn start_execution_with_arch(
        &mut self,
        capabilities: &Capabilities,
        enable_macro_hle: bool,
        is_ampere: bool,
        code: &[i32],
        argument: i32,
    ) -> MacroStartResult {
        self.start_execution_with_arch_va(
            capabilities,
            enable_macro_hle,
            is_ampere,
            code,
            u64::MAX,
            argument,
        )
    }

    /// Like [`Self::start_execution_with_arch`], recording `argument_gpu_va` so
    /// indirect HLE macros whose first word resides in a GPU-written buffer
    /// (such as Ampere `SetComputeIndirectGrid`) can resolve its physical address.
    pub fn start_execution_with_arch_va(
        &mut self,
        capabilities: &Capabilities,
        enable_macro_hle: bool,
        is_ampere: bool,
        code: &[i32],
        argument_gpu_va: u64,
        argument: i32,
    ) -> MacroStartResult {
        self.argument = argument;
        self.argument_gpu_va = argument_gpu_va;
        self.execution_pending = true;

        if self.execution_engine.is_none() {
            if enable_macro_hle {
                let matched = if is_ampere {
                    let word_start = self.position.saturating_mul(3);
                    code.get(word_start..)
                        .and_then(|slice| try_get_ampere_macro_hle_function(slice, capabilities))
                } else {
                    code.get(self.position..)
                        .and_then(|slice| try_get_macro_hle_function(slice, capabilities))
                };
                if let Some(name) = matched {
                    self.hle_function = name;
                }
            }

            self.execution_engine = Some(Box::new(MacroInterpreter::new()));
        }

        // Certain HLE functions skip GPU flushes for performance.
        match self.hle_function {
            MacroHleFunctionName::DrawElementsIndirect
            | MacroHleFunctionName::SetComputeIndirectGrid => MacroStartResult::SkipFlush(1),
            MacroHleFunctionName::MultiDrawElementsIndirectCount => MacroStartResult::SkipFlush(2),
            _ => MacroStartResult::None,
        }
    }

    /// If a matched HLE macro is pending execution, consumes its pending flag
    /// and invokes `f` with `(function, arg0, &mut fifo)`, clearing the FIFO in
    /// place afterwards so its backing allocation is reused across draws.
    pub fn execute_pending_hle<F>(&mut self, f: F) -> bool
    where
        F: FnOnce(MacroHleFunctionName, i32, &mut std::collections::VecDeque<FifoWord>),
    {
        self.execute_pending_hle_with_va(|func, arg0, _va, fifo| f(func, arg0, fifo))
    }

    /// Like [`Self::execute_pending_hle`], also supplying `arg0`'s GPU virtual
    /// address to the callback.
    pub fn execute_pending_hle_with_va<F>(&mut self, f: F) -> bool
    where
        F: FnOnce(MacroHleFunctionName, i32, u64, &mut std::collections::VecDeque<FifoWord>),
    {
        if self.execution_pending && self.hle_function != MacroHleFunctionName::None {
            self.execution_pending = false;
            let arg0_va = self.argument_gpu_va;
            if let Some(engine) = self.execution_engine.as_mut() {
                let fifo = engine.fifo_mut();
                f(self.hle_function, self.argument, arg0_va, fifo);
                fifo.clear();
            } else {
                let mut empty = std::collections::VecDeque::new();
                f(self.hle_function, self.argument, arg0_va, &mut empty);
            }
            return true;
        }
        false
    }

    /// Executes the pending macro program.
    ///
    /// Does nothing if no execution is pending.
    pub fn execute(&mut self, code: &[i32], state: &mut dyn IDeviceState) {
        if self.execution_pending {
            self.execution_pending = false;
            if let Some(engine) = &mut self.execution_engine {
                engine.execute(&code[self.position..], state, self.argument);
            }
        }
    }

    /// Executes the pending macro program using the Turing/Ampere `MMEv2`
    /// 96-bit VLIW interpreter, where `position` is an instruction index
    /// (3 words per instruction).
    pub fn execute_mme2(
        &mut self,
        code: &[i32],
        shared: &mut super::Mme2SharedState,
        state: &mut dyn super::Mme2Target,
        memory: Option<&crate::memory::MemoryManager>,
        sync: Option<&crate::synchronization::SynchronizationManager>,
    ) {
        if self.execution_pending {
            self.execution_pending = false;
            if let Some(engine) = &mut self.execution_engine {
                super::execute_mme2(
                    code,
                    self.position,
                    self.argument,
                    engine.fifo_mut(),
                    shared,
                    state,
                    memory,
                    sync,
                );
            }
        }
    }

    /// Pushes an argument to the execution engine's FIFO.
    pub fn push_argument(&mut self, gpu_va: u64, argument: i32) {
        if let Some(engine) = &mut self.execution_engine {
            engine.fifo_mut().push_back(FifoWord::new(gpu_va, argument));
        }
    }

    /// Pushes consecutive command buffer words, the first one located at
    /// `gpu_va`, to the execution engine's FIFO.
    pub fn push_arguments(&mut self, gpu_va: u64, arguments: &[i32]) {
        if let Some(engine) = &mut self.execution_engine {
            engine
                .fifo_mut()
                .extend(arguments.iter().enumerate().map(|(i, &argument)| {
                    // Wrapping: host command buffers have a `u64::MAX` base.
                    FifoWord::new(gpu_va.wrapping_add(i as u64 * 4), argument)
                }));
        }
    }

    /// Drains the queued arguments.
    #[cfg(test)]
    pub fn take_arguments(&mut self) -> Vec<FifoWord> {
        self.execution_engine
            .as_mut()
            .map_or_else(Vec::new, |engine| engine.fifo_mut().drain(..).collect())
    }
}

/// Result of [`Macro::start_execution`] indicating flush skip requests.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MacroStartResult {
    /// No special action needed.
    None,
    /// Skip the given number of command buffer flushes.
    SkipFlush(i32),
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn new_macro_position() {
        let m = Macro::new(42);
        assert_eq!(m.position(), 42);
        assert!(!m.execution_pending);
    }

    #[test]
    fn start_and_execute_interpreter() {
        let mut m = Macro::new(0);
        // Three-word program: prefetch reads [0], step reads [1] (exit), delay slot reads [2].
        let code = vec![0x0000_0090_i32, 0x0000_0090_i32, 0x0000_0090_i32];

        let caps = Capabilities::default();
        let result = m.start_execution(&caps, false, &code, 0);
        assert_eq!(result, MacroStartResult::None);
        assert!(m.execution_pending);

        // Execute against a dummy device state.
        let mut state = DummyDeviceState;
        m.execute(&code, &mut state);
        assert!(!m.execution_pending);
    }

    #[test]
    fn push_argument_before_engine_is_noop() {
        let mut m = Macro::new(0);
        // No engine yet, should not panic.
        m.push_argument(0x1000, 42);
    }

    #[test]
    fn push_argument_after_start() {
        let mut m = Macro::new(0);
        let code = vec![0x0000_0090_i32, 0x0000_0090_i32, 0x0000_0090_i32];
        let caps = Capabilities::default();
        m.start_execution(&caps, false, &code, 0);
        m.start_execution(&caps, false, &code, 0);
        m.push_argument(0x1000, 99);

        // Engine should have the argument in its FIFO.
        if let Some(engine) = &mut m.execution_engine {
            assert_eq!(engine.fifo_mut().len(), 1);
        }
    }

    /// Dummy device state for testing.
    struct DummyDeviceState;

    impl IDeviceState for DummyDeviceState {
        fn read(&self, _offset: i32) -> i32 {
            0
        }
        fn write(&mut self, _offset: i32, _data: i32) {}
    }
}
