// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! GPU macro program wrapper.
//!
//! Corresponds to C# `Ryujinx.Graphics.Gpu.Engine.MME.Macro`.
//!
//! Each macro slot holds a code position, its arguments, and whatever runs it:
//!
//! - an HLE function, if the code is known,
//! - [`MacroCompiled`] for other `MMEv1` macros, or [`MacroInterpreter`] if the code
//!   could not be decoded,
//! - `execute_mme2` for other `MMEv2` macros,
//! - [`MacroJit`] for either of them once they ran `JIT_THRESHOLD` times.
//!
//! The FIFO class loads code and start addresses, then triggers execution through
//! [`Macro::start_execution`] and [`Macro::execute_typed`].

use std::collections::VecDeque;
use std::sync::OnceLock;

use ryujinx_graphics_gal::Capabilities;

use super::macro_hle_table::{try_get_ampere_macro_hle_function, try_get_macro_hle_function};
use super::{
    FifoWord, IMacroEE, MacroCompiled, MacroHleFunctionName, MacroInterpreter, MacroJit,
    Mme2SharedState, Mme2Target,
};
use crate::memory::MemoryManager;
use crate::synchronization::SynchronizationManager;

/// Number of times a macro has to run before it is compiled to native code.
const JIT_THRESHOLD: u32 = 64;

/// Number of code words that decide which HLE function a macro matches. No known macro
/// is longer, and looking for variants of them does not go beyond this either.
const HLE_MATCH_WORDS: usize = 3 * 128;

/// Whether hot macros are compiled to native code (unless `RYUJINX_NO_MME_JIT` is set).
fn jit_enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| std::env::var_os("RYUJINX_NO_MME_JIT").is_none() && !trace_enabled())
}

/// Whether each instruction is to be logged, which only [`MacroInterpreter`] does.
fn trace_enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| std::env::var_os("RYUJINX_GPU_METHOD_TRACE").is_some())
}

/// What a macro was turned into to run it.
enum Program {
    /// Nothing, either because it did not run yet or because it is an `MMEv2` macro
    /// without native code.
    None,
    /// `MMEv1` macro that is interpreted.
    Interpreted(MacroInterpreter),
    /// `MMEv1` macro.
    Mme1 {
        vm: MacroCompiled,
        jit: Option<MacroJit>,
    },
    /// `MMEv2` macro with native code, and the code it is made from.
    Mme2 {
        jit: MacroJit,
        start: usize,
        source: Box<[i32]>,
    },
}

/// Outcome of looking for an HLE function.
enum HleSearch {
    /// There was no search yet, or the code was replaced since.
    Pending,
    /// HLE functions are not to be used.
    Disabled,
    /// The code has none. Holds the version of the macro code that this applies to, which
    /// is not known before the macro is executed.
    NotFound(Option<u64>),
    /// The code has one. Holds the words that were looked at, as the version of the macro
    /// code is never passed to macros that only run their HLE function.
    Found(Box<[i32]>),
}

/// GPU macro program slot.
///
/// Wraps a code position and what runs the code, which is selected on the first call.
pub struct Macro {
    /// Word offset into the macro code array (instruction index for `MMEv2`).
    position: usize,
    /// Arguments that were pushed and not used yet.
    fifo: VecDeque<FifoWord>,
    /// Whether an execution was started before.
    started: bool,
    /// Whether execution is pending (start was called but execute hasn't run).
    execution_pending: bool,
    /// First argument for the pending execution.
    argument: i32,
    /// GPU virtual address of the first argument word (or `u64::MAX` for host CBs).
    argument_gpu_va: u64,
    /// Detected HLE function name (if any).
    hle_function: MacroHleFunctionName,
    /// Where `hle_function` comes from, and the code it is valid for.
    hle_search: HleSearch,
    program: Program,
    /// Version of the macro code that `program` is known to match.
    code_epoch: u64,
    /// Executions until the macro is compiled to native code. `None` if that was
    /// already attempted.
    calls_until_jit: Option<u32>,
}

impl Macro {
    /// Creates a new macro slot at the given code position.
    #[must_use]
    pub fn new(position: i32) -> Self {
        Self {
            position: position as usize,
            fifo: VecDeque::new(),
            started: false,
            execution_pending: false,
            argument: 0,
            argument_gpu_va: u64::MAX,
            hle_function: MacroHleFunctionName::None,
            hle_search: HleSearch::Pending,
            program: Program::None,
            code_epoch: 0,
            calls_until_jit: Some(JIT_THRESHOLD),
        }
    }

    /// Returns the code start position (word offset).
    #[must_use]
    pub const fn position(&self) -> usize {
        self.position
    }

    /// Returns whether this macro slot matched an HLE implementation.
    #[inline]
    #[must_use]
    pub const fn is_hle(&self) -> bool {
        !matches!(self.hle_function, MacroHleFunctionName::None)
    }

    /// Returns whether any leftover arguments are already queued in `self.fifo`.
    #[inline]
    #[must_use]
    pub fn has_queued_arguments(&self) -> bool {
        !self.fifo.is_empty()
    }

    /// Looks for an HLE function on the first call, and again once the code was replaced.
    fn prepare(
        &mut self,
        capabilities: &Capabilities,
        enable_macro_hle: bool,
        is_ampere: bool,
        code: &[i32],
    ) {
        self.started = true;
        let start = if is_ampere {
            self.position.saturating_mul(3)
        } else {
            self.position
        };
        let code = code.get(start..).unwrap_or_default();
        let looked_at = &code[..code.len().min(HLE_MATCH_WORDS)];
        match &self.hle_search {
            HleSearch::Disabled | HleSearch::NotFound(_) => return,
            HleSearch::Found(source) if **source == *looked_at => return,
            HleSearch::Found(_) | HleSearch::Pending => {}
        }

        self.hle_function = MacroHleFunctionName::None;
        if !enable_macro_hle {
            self.hle_search = HleSearch::Disabled;
            return;
        }
        let matched = if is_ampere {
            try_get_ampere_macro_hle_function(code, capabilities)
        } else {
            try_get_macro_hle_function(code, capabilities)
        };
        self.hle_search = if let Some(name) = matched {
            self.hle_function = name;
            HleSearch::Found(looked_at.into())
        } else {
            HleSearch::NotFound(None)
        };
    }

    /// Sets the first argument and marks execution pending.
    pub fn start_execution(
        &mut self,
        capabilities: &Capabilities,
        enable_macro_hle: bool,
        code: &[i32],
        argument: i32,
    ) -> MacroStartResult {
        self.start_execution_with_arch(capabilities, enable_macro_hle, false, code, argument)
    }

    /// Ensures the macro's HLE function is known, returning any `SkipFlush` hint
    /// required BEFORE fetching the next GPFIFO entry holding the macro's arguments
    /// (e.g. Ampere `SetComputeIndirectGrid` where `arg0` itself lives in the 12-byte
    /// GPU-written indirect buffer).
    pub fn peek_skip_flush_with_arch(
        &mut self,
        capabilities: &Capabilities,
        enable_macro_hle: bool,
        is_ampere: bool,
        code: &[i32],
    ) -> MacroStartResult {
        self.prepare(capabilities, enable_macro_hle, is_ampere, code);
        if self.hle_function.is_first_argument_indirect() {
            self.hle_function.skip_flush()
        } else {
            MacroStartResult::None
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

        self.prepare(capabilities, enable_macro_hle, is_ampere, code);
        self.hle_function.skip_flush()
    }

    /// If a matched HLE macro is pending execution, consumes its pending flag
    /// and invokes `f` with `(function, arg0, &mut fifo)`, clearing the FIFO in
    /// place afterwards so its backing allocation is reused across draws.
    pub fn execute_pending_hle<F>(&mut self, f: F) -> bool
    where
        F: FnOnce(MacroHleFunctionName, i32, &mut VecDeque<FifoWord>),
    {
        self.execute_pending_hle_with_va(|func, arg0, _va, fifo| f(func, arg0, fifo))
    }

    /// Like [`Self::execute_pending_hle`], also supplying `arg0`'s GPU virtual
    /// address to the callback.
    pub fn execute_pending_hle_with_va<F>(&mut self, f: F) -> bool
    where
        F: FnOnce(MacroHleFunctionName, i32, u64, &mut VecDeque<FifoWord>),
    {
        if self.execution_pending && self.hle_function != MacroHleFunctionName::None {
            self.execution_pending = false;
            f(
                self.hle_function,
                self.argument,
                self.argument_gpu_va,
                &mut self.fifo,
            );
            self.fifo.clear();
            return true;
        }
        false
    }

    /// Like [`Self::execute_pending_hle_with_va`], passing trailing arguments
    /// directly as a zero-copy slice when no leftover FIFO arguments are queued.
    pub fn execute_pending_hle_slice_with_va<F>(
        &mut self,
        rest_va: u64,
        rest_args: &[i32],
        f: F,
    ) -> bool
    where
        F: FnOnce(MacroHleFunctionName, i32, u64, &mut super::macro_hle::MacroArgs<'_>),
    {
        if self.execution_pending && self.hle_function != MacroHleFunctionName::None {
            self.execution_pending = false;
            if self.fifo.is_empty() {
                let mut args = super::macro_hle::MacroArgs::from_slice(rest_args, rest_va);
                f(
                    self.hle_function,
                    self.argument,
                    self.argument_gpu_va,
                    &mut args,
                );
            } else {
                self.push_arguments(rest_va, rest_args);
                let mut args = super::macro_hle::MacroArgs::from_fifo(&mut self.fifo);
                f(
                    self.hle_function,
                    self.argument,
                    self.argument_gpu_va,
                    &mut args,
                );
                self.fifo.clear();
            }
            return true;
        }
        false
    }

    /// Forgets the program if it was made from other code than `code`, which is that of
    /// the macro. If that version of the code was not searched for an HLE function yet,
    /// the next start does so.
    fn validate(&mut self, is_mme2: bool, code: &[i32], code_epoch: u64) {
        if let HleSearch::NotFound(epoch) = &mut self.hle_search {
            if *epoch.get_or_insert(code_epoch) != code_epoch {
                self.hle_search = HleSearch::Pending;
            }
        }
        let is_valid = match &self.program {
            Program::Mme1 { vm, .. } => {
                !is_mme2 && (self.code_epoch == code_epoch || vm.matches(code))
            }
            Program::Mme2 { start, source, .. } => {
                is_mme2
                    && (self.code_epoch == code_epoch
                        || code.get(*start..*start + source.len()) == Some(&**source))
            }
            Program::None | Program::Interpreted(_) => self.code_epoch == code_epoch,
        };
        if !is_valid {
            self.program = Program::None;
            self.calls_until_jit = Some(JIT_THRESHOLD);
        }
        self.code_epoch = code_epoch;
    }

    /// Counts an execution. Returns true once, when it is time to compile the macro.
    fn is_jit_due(&mut self) -> bool {
        match &mut self.calls_until_jit {
            Some(0) => {
                self.calls_until_jit = None;
                jit_enabled()
            }
            Some(calls) => {
                *calls -= 1;
                false
            }
            None => false,
        }
    }

    /// Executes the pending `MMEv1` macro program.
    ///
    /// `code_epoch` has to change whenever `code` does. Does nothing if no execution is
    /// pending.
    pub fn execute_typed<S: Mme2Target>(&mut self, code: &[i32], code_epoch: u64, state: &mut S) {
        if !std::mem::take(&mut self.execution_pending) {
            return;
        }
        let code = code.get(self.position..).unwrap_or_default();
        self.validate(false, code, code_epoch);
        if matches!(self.program, Program::None) {
            let vm = if trace_enabled() {
                None
            } else {
                MacroCompiled::compile(code)
            };
            self.program = vm.map_or_else(
                || Program::Interpreted(MacroInterpreter::new()),
                |vm| Program::Mme1 { vm, jit: None },
            );
        }

        let is_jit_due = self.is_jit_due();
        match &mut self.program {
            Program::Mme1 { vm, jit } => {
                if is_jit_due {
                    let direct_writes = state.register_window().is_some();
                    *jit = MacroJit::compile_mme1(vm, direct_writes)
                        .inspect_err(|error| log_jit_error(self.position, error))
                        .ok();
                }
                if let Some(jit) = jit {
                    jit.execute_mme1(&mut self.fifo, state, self.argument);
                } else {
                    vm.execute(&mut self.fifo, state, self.argument);
                }
            }
            Program::Interpreted(interpreter) => {
                std::mem::swap(interpreter.fifo_mut(), &mut self.fifo);
                interpreter.execute(code, state, self.argument);
                std::mem::swap(interpreter.fifo_mut(), &mut self.fifo);
            }
            Program::None | Program::Mme2 { .. } => unreachable!("replaced above"),
        }
    }

    /// Executes the pending Turing/Ampere `MMEv2` macro program, where `position` is an
    /// instruction index (3 words per instruction).
    ///
    /// `code_epoch` has to change whenever `code` does. Does nothing if no execution is
    /// pending.
    pub fn execute_mme2<S: Mme2Target>(
        &mut self,
        code: &[i32],
        code_epoch: u64,
        shared: &mut Mme2SharedState,
        state: &mut S,
        memory: Option<&MemoryManager>,
        sync: Option<&SynchronizationManager>,
    ) {
        if !std::mem::take(&mut self.execution_pending) {
            return;
        }
        self.validate(true, code, code_epoch);
        if self.is_jit_due() {
            let direct_writes = state.register_window().is_some();
            match MacroJit::compile_mme2(code, self.position, direct_writes) {
                Ok((jit, words)) => {
                    self.program = Program::Mme2 {
                        jit,
                        start: words.start,
                        source: code[words].into(),
                    };
                }
                Err(error) => log_jit_error(self.position, &error),
            }
        }
        if let Program::Mme2 { jit, .. } = &self.program {
            jit.execute_mme2(&mut self.fifo, shared, state, memory, sync, self.argument);
        } else {
            super::execute_mme2(
                code,
                self.position,
                self.argument,
                &mut self.fifo,
                shared,
                state,
                memory,
                sync,
            );
        }
    }

    /// Executes the pending `MMEv1` macro program directly over a raw slice of
    /// trailing command-buffer words when `self.fifo` is empty.
    pub fn execute_typed_slice<S: Mme2Target>(
        &mut self,
        code: &[i32],
        code_epoch: u64,
        rest_va: u64,
        rest_args: &[i32],
        state: &mut S,
    ) {
        if !self.fifo.is_empty() {
            self.push_arguments(rest_va, rest_args);
            self.execute_typed(code, code_epoch, state);
            return;
        }
        if !std::mem::take(&mut self.execution_pending) {
            return;
        }
        let code = code.get(self.position..).unwrap_or_default();
        self.validate(false, code, code_epoch);
        if matches!(self.program, Program::None) {
            let vm = if trace_enabled() {
                None
            } else {
                MacroCompiled::compile(code)
            };
            self.program = vm.map_or_else(
                || Program::Interpreted(MacroInterpreter::new()),
                |vm| Program::Mme1 { vm, jit: None },
            );
        }

        let is_jit_due = self.is_jit_due();
        let fifo = &mut self.fifo;
        let argument = self.argument;
        let position = self.position;
        match &mut self.program {
            Program::Mme1 { vm, jit } => {
                if is_jit_due {
                    let direct_writes = state.register_window().is_some();
                    *jit = MacroJit::compile_mme1(vm, direct_writes)
                        .inspect_err(|error| log_jit_error(position, error))
                        .ok();
                }
                let consumed = if let Some(jit) = jit {
                    jit.execute_mme1_slice(rest_args, state, argument)
                } else {
                    vm.execute_slice(rest_args, state, argument)
                };
                if consumed < rest_args.len() {
                    let rem_va = rest_va.wrapping_add(consumed as u64 * 4);
                    let rem = &rest_args[consumed..];
                    fifo.reserve(rem.len());
                    for (i, &w) in rem.iter().enumerate() {
                        fifo.push_back(FifoWord::new(rem_va.wrapping_add(i as u64 * 4), w));
                    }
                }
            }
            Program::Interpreted(interpreter) => {
                fifo.reserve(rest_args.len());
                for (i, &w) in rest_args.iter().enumerate() {
                    fifo.push_back(FifoWord::new(rest_va.wrapping_add(i as u64 * 4), w));
                }
                std::mem::swap(interpreter.fifo_mut(), fifo);
                interpreter.execute(code, state, argument);
                std::mem::swap(interpreter.fifo_mut(), fifo);
            }
            Program::None | Program::Mme2 { .. } => unreachable!("replaced above"),
        }
    }

    /// Executes the pending Turing/Ampere `MMEv2` macro program directly over a
    /// raw slice of trailing command-buffer words when `self.fifo` is empty.
    #[allow(clippy::too_many_arguments)]
    pub fn execute_mme2_slice<S: Mme2Target>(
        &mut self,
        code: &[i32],
        code_epoch: u64,
        rest_va: u64,
        rest_args: &[i32],
        shared: &mut Mme2SharedState,
        state: &mut S,
        memory: Option<&MemoryManager>,
        sync: Option<&SynchronizationManager>,
    ) {
        if !self.fifo.is_empty() {
            self.push_arguments(rest_va, rest_args);
            self.execute_mme2(code, code_epoch, shared, state, memory, sync);
            return;
        }
        if !std::mem::take(&mut self.execution_pending) {
            return;
        }
        self.validate(true, code, code_epoch);
        if self.is_jit_due() {
            let direct_writes = state.register_window().is_some();
            match MacroJit::compile_mme2(code, self.position, direct_writes) {
                Ok((jit, words)) => {
                    self.program = Program::Mme2 {
                        jit,
                        start: words.start,
                        source: code[words].into(),
                    };
                }
                Err(error) => log_jit_error(self.position, &error),
            }
        }
        if let Program::Mme2 { jit, .. } = &self.program {
            jit.execute_mme2_slice(rest_args, shared, state, memory, sync, self.argument);
        } else {
            super::execute_mme2_slice(
                code,
                self.position,
                self.argument,
                rest_args,
                shared,
                state,
                memory,
                sync,
            );
        }
    }

    /// Number of words the code of an `MMEv1` macro has, if it ran already and could be
    /// decoded.
    #[must_use]
    pub fn mme1_code_len(&self) -> Option<usize> {
        match &self.program {
            Program::Mme1 { vm, .. } => Some(vm.code_len()),
            _ => None,
        }
    }

    /// Pushes an argument. This is ignored before the first start.
    pub fn push_argument(&mut self, gpu_va: u64, argument: i32) {
        if self.started {
            self.fifo.push_back(FifoWord::new(gpu_va, argument));
        }
    }

    /// Pushes consecutive command buffer words, the first one located at
    /// `gpu_va`. They are ignored before the first start.
    pub fn push_arguments(&mut self, gpu_va: u64, arguments: &[i32]) {
        if self.started {
            self.fifo
                .extend(arguments.iter().enumerate().map(|(i, &argument)| {
                    // Wrapping: host command buffers have a `u64::MAX` base.
                    FifoWord::new(gpu_va.wrapping_add(i as u64 * 4), argument)
                }));
        }
    }

    /// Drains the queued arguments.
    #[cfg(test)]
    pub fn take_arguments(&mut self) -> Vec<FifoWord> {
        self.fifo.drain(..).collect()
    }
}

/// Logs why a macro keeps being interpreted.
fn log_jit_error(position: usize, error: &super::MmeJitError) {
    tracing::debug!("macro at {position:#x} not compiled to native code: {error}");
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
    use ryujinx_graphics_device::IDeviceState;

    use super::*;
    use crate::engine::mme::macro_compiled::tests::{
        NOP, Recorder, exit, imm_op, interpret_from, method, sample_macros,
    };
    use crate::engine::mme::macro_jit::tests::{encode, idle_inst};
    use crate::engine::mme::mme2_interpreter::{alu_op, out_op, reg};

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
        m.execute_typed(&code, 0, &mut state);
        assert!(!m.execution_pending);
    }

    #[test]
    fn push_argument_before_start_is_noop() {
        let mut m = Macro::new(0);
        m.push_argument(0x1000, 42);
        assert_eq!(m.take_arguments(), []);
    }

    #[test]
    fn push_argument_after_start() {
        let mut m = Macro::new(0);
        let code = vec![0x0000_0090_i32, 0x0000_0090_i32, 0x0000_0090_i32];
        let caps = Capabilities::default();
        m.start_execution(&caps, false, &code, 0);
        m.start_execution(&caps, false, &code, 0);
        m.push_argument(0x1000, 99);

        assert_eq!(m.take_arguments().len(), 1);
    }

    fn is_native(m: &Macro) -> bool {
        matches!(
            m.program,
            Program::Mme1 { jit: Some(_), .. } | Program::Mme2 { .. }
        )
    }

    #[test]
    fn hot_mme1_macros_are_compiled_once_and_keep_working() {
        for (name, body) in sample_macros() {
            // Not at the start of the code, and followed by something else.
            let code = [&[0x5A; 7][..], &body, &[0x5A; 7]].concat();
            let mut m = Macro::new(7);
            let mut state = Recorder::new(3);
            let mut expected = state.clone();
            for call in 0..2 * JIT_THRESHOLD as i32 {
                let args = [call, 0x1234 + call, 3];
                let outcome = interpret_from(expected, &body, call % 5, &args);
                expected = outcome.state;

                m.start_execution(&Capabilities::default(), false, &code, call % 5);
                m.push_arguments(0, &args);
                m.execute_typed(&code, 1, &mut state);
                assert_eq!(m.take_arguments(), Vec::from(outcome.left), "{name}");
                assert_eq!(is_native(&m), call >= JIT_THRESHOLD as i32, "{name}");
            }
            assert_eq!(state, expected, "{name}");
        }
    }

    #[test]
    fn hot_mme2_macros_are_compiled_once_and_keep_working() {
        // DWRITE(LOAD0, LOAD1), and the method of the next one is LOAD0.
        let mut write = idle_inst();
        write.alu[0].op = alu_op::DWRITE;
        write.alu[0].src = [reg::LOAD0, reg::LOAD1];
        write.out[0].mthd = out_op::LOAD0;
        write.end_next = true;
        let mut send = idle_inst();
        send.out[0].emit = out_op::LOAD0;
        let code = encode(&[idle_inst(), write, send, write, write]);

        let mut m = Macro::new(1);
        let mut shared = Mme2SharedState::new();
        let mut state = Recorder::new(0);
        state.writes.clear();
        for call in 0..2 * JIT_THRESHOLD as i32 {
            m.start_execution_with_arch(&Capabilities::default(), false, true, &code, call);
            m.push_arguments(0, &[call * 3, call * 5, 9]);
            m.execute_mme2(&code, 1, &mut shared, &mut state, None, None);
            assert_eq!(m.take_arguments(), []);
            assert_eq!(shared.dram_read(call as u32), call as u32 * 3);
            assert_eq!(state.writes.pop(), Some((call * 4, call * 5)));
            assert_eq!(is_native(&m), call >= JIT_THRESHOLD as i32);
        }
    }

    #[test]
    fn replaced_code_is_noticed() {
        // Sends R1 plus some constant.
        let program = |method_addr: i32, plus: i32| {
            vec![
                imm_op(1, 2, 0, 0, method(method_addr, 0)),
                exit(imm_op(1, 4, 0, 1, plus)),
                NOP,
                NOP,
            ]
        };
        let mut m = Macro::new(0);
        let mut run = |code: &[i32], epoch: u64| {
            let mut state = Recorder::new(0);
            m.start_execution(&Capabilities::default(), false, code, 100);
            m.execute_typed(code, epoch, &mut state);
            (state.writes, is_native(&m))
        };
        let (old, mut new) = (program(0x800, 1), program(0x804, 2));
        for _ in 0..=JIT_THRESHOLD {
            assert_eq!(run(&old, 1).0, [(0x800, 101)]);
        }
        assert!(run(&old, 1).1);
        // Another macro was loaded.
        assert_eq!(run(&old, 2), (vec![(0x800, 101)], true));
        assert_eq!(run(&new, 3), (vec![(0x804, 102)], false));
        for _ in 0..=JIT_THRESHOLD {
            run(&new, 3);
        }
        // Behind the end.
        new[3] ^= 0x100;
        assert_eq!(run(&new, 4), (vec![(0x804, 102)], true));
    }

    #[test]
    fn replaced_mme2_code_is_noticed() {
        let program = |byte_off: u16| {
            let mut inst = idle_inst();
            inst.imm[0] = byte_off / 4;
            (inst.out[0].mthd, inst.out[0].emit) = (out_op::IMM0, out_op::LOAD0);
            inst.end_next = true;
            encode(&[inst, idle_inst()])
        };
        let mut m = Macro::new(0);
        let mut run = |code: &[i32], epoch: u64| {
            let mut state = Recorder::new(0);
            m.start_execution_with_arch(&Capabilities::default(), false, true, code, 5);
            let mut shared = Mme2SharedState::new();
            m.execute_mme2(code, epoch, &mut shared, &mut state, None, None);
            (state.writes, is_native(&m))
        };
        for _ in 0..=JIT_THRESHOLD {
            run(&program(0x800), 1);
        }
        assert_eq!(run(&program(0x800), 2), (vec![(0x800, 5)], true));
        assert_eq!(run(&program(0x804), 3), (vec![(0x804, 5)], false));
    }

    /// `MMEv1` macro that draws, which there is an HLE function for.
    fn draw_arrays_macro() -> Vec<i32> {
        let set_method = |byte_off| imm_op(1, 2, 0, 0, method(byte_off, 0));
        let fetch_and_send = |byte_off| imm_op(1, 6, 0, 0, method(byte_off, 0));
        vec![
            set_method(0x1618),
            imm_op(1, 4, 0, 1, 0),
            fetch_and_send(0xD74),
            fetch_and_send(0xD78),
            set_method(0x1614),
            exit(imm_op(1, 4, 0, 0, 0)),
            NOP,
        ]
    }

    /// `MMEv1` macro of the same length that sends its argument to `byte_off`, which
    /// there is none for.
    fn send_argument_macro(byte_off: i32) -> Vec<i32> {
        let mut code = vec![
            imm_op(1, 2, 0, 0, method(byte_off, 0)),
            exit(imm_op(1, 4, 0, 1, 0)),
        ];
        code.resize(draw_arrays_macro().len(), NOP);
        code
    }

    #[test]
    fn replaced_code_is_not_run_by_the_hle_function_of_the_old_code() {
        let caps = Capabilities::default();
        // Not at the start of the code, and followed by something else.
        let at_seven = |body: Vec<i32>| [&[NOP; 7][..], &body, &[NOP; 7]].concat();
        let mut draw = at_seven(draw_arrays_macro());
        let other = at_seven(send_argument_macro(0x800));

        let mut m = Macro::new(7);
        m.start_execution(&caps, true, &draw, 4);
        assert_eq!(m.hle_function, MacroHleFunctionName::DrawArrays);
        assert!(m.execute_pending_hle(|_, _, _| {}));

        // Code that is not part of the macro does not matter.
        draw[0] ^= 0x100;
        *draw.last_mut().unwrap() ^= 0x100;
        m.start_execution(&caps, true, &draw, 4);
        assert_eq!(m.hle_function, MacroHleFunctionName::DrawArrays);
        assert!(m.execute_pending_hle(|_, _, _| {}));

        // Another macro took its place, without the start address being set again.
        m.start_execution(&caps, true, &other, 5);
        assert!(!m.is_hle());
        assert!(!m.execute_pending_hle(|_, _, _| panic!("is not that macro anymore")));
        let mut state = Recorder::new(0);
        m.execute_typed(&other, 2, &mut state);
        assert_eq!(state.writes, [(0x800, 5)]);

        // The version of the code tells that it was replaced once more, so the first
        // execution is that of the code itself.
        m.start_execution(&caps, true, &draw, 6);
        m.execute_typed(&draw, 3, &mut Recorder::new(0));
        m.start_execution(&caps, true, &draw, 6);
        assert_eq!(m.hle_function, MacroHleFunctionName::DrawArrays);
    }

    #[test]
    fn peeking_notices_replaced_code() {
        let caps = Capabilities::default();
        let mut m = Macro::new(0);
        m.peek_skip_flush_with_arch(&caps, true, false, &draw_arrays_macro());
        assert!(m.is_hle());
        m.peek_skip_flush_with_arch(&caps, true, false, &send_argument_macro(0x800));
        assert!(!m.is_hle());
    }

    #[test]
    fn hle_functions_are_searched_once_per_version_of_the_code() {
        let caps = Capabilities::default();
        let code = send_argument_macro(0x800);
        let mut m = Macro::new(0);
        let mut run = |epoch: u64| {
            m.start_execution(&caps, true, &code, 0);
            m.execute_typed(&code, epoch, &mut Recorder::new(0));
            match m.hle_search {
                HleSearch::NotFound(epoch) => epoch,
                HleSearch::Pending => None,
                HleSearch::Disabled | HleSearch::Found(_) => panic!("unexpected outcome"),
            }
        };
        assert_eq!(run(8), Some(8));
        assert_eq!(run(8), Some(8));
        assert_eq!(run(9), None, "the next start has to search again");
        assert_eq!(run(9), Some(9));

        // Those that were started without HLE functions stay that way.
        let code = draw_arrays_macro();
        let mut m = Macro::new(0);
        for (enable_macro_hle, epoch) in [(false, 1), (true, 1), (true, 2), (true, 2)] {
            m.start_execution(&caps, enable_macro_hle, &code, 0);
            m.execute_typed(&code, epoch, &mut Recorder::new(0));
            assert!(!m.is_hle());
        }
    }

    #[test]
    fn unsupported_and_endless_macros_are_interpreted() {
        // No end within reach.
        let code = vec![NOP; 0x10000];
        let mut m = Macro::new(0);
        let mut state = Recorder::new(0);
        m.start_execution(&Capabilities::default(), false, &code, 0);
        m.execute_typed(&code, 0, &mut state);
        assert!(matches!(m.program, Program::Interpreted(_)));

        // Two control operations at once.
        let mut inst = idle_inst();
        inst.alu[0].op = alu_op::JAL;
        inst.imm[0] = 1;
        inst.alu[1].op = alu_op::LOOP;
        inst.imm[1] = 1;
        inst.out[0].emit = out_op::LOAD0;
        let code = encode(&[inst]);
        let mut m = Macro::new(0);
        for call in 0..2 * JIT_THRESHOLD as i32 {
            m.start_execution_with_arch(&Capabilities::default(), false, true, &code, call);
            let mut shared = Mme2SharedState::new();
            m.execute_mme2(&code, 0, &mut shared, &mut state, None, None);
            assert_eq!(state.writes.pop(), Some((0, call)));
        }
        assert!(matches!(m.program, Program::None));
        assert_eq!(m.calls_until_jit, None, "is not attempted again");
    }

    #[test]
    fn position_outside_of_the_code_does_nothing() {
        let mut m = Macro::new(100);
        let mut state = Recorder::new(0);
        m.start_execution(&Capabilities::default(), true, &[0; 8], 0);
        m.execute_typed(&[0; 8], 0, &mut state);
        assert_eq!(state.writes, []);
    }

    #[test]
    fn indirect_functions_skip_flushes() {
        use MacroHleFunctionName as Name;
        for (name, skips, first) in [
            (Name::DrawArraysIndirect, 1, false),
            (Name::DrawElementsIndirect, 1, false),
            (Name::AmpereDrawArraysIndirect, 1, false),
            (Name::AmpereDrawMeshTasksIndirect, 1, true),
            (Name::SetComputeIndirectGrid, 1, true),
            (Name::MultiDrawArraysIndirectCount, 2, false),
            (Name::MultiDrawElementsIndirectCount, 2, false),
            (Name::AmpereMultiDrawElementsIndirectCount, 2, false),
            (Name::AmpereMultiDrawMeshTasksIndirectCount, 2, false),
        ] {
            assert_eq!(name.skip_flush(), MacroStartResult::SkipFlush(skips));
            assert_eq!(name.is_first_argument_indirect(), first);
        }
        for name in [Name::None, Name::DrawArrays, Name::BindUniformBuffer] {
            assert_eq!(name.skip_flush(), MacroStartResult::None);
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

    impl Mme2Target for DummyDeviceState {}
}
