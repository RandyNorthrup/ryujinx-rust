// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! Native code for hot MME macros.
//!
//! Maxwell `MMEv1` macros are translated from the blocks of [`MacroCompiled`], Ampere
//! `MMEv2` macros from their VLIW instructions. Registers, method address, carry flag,
//! loop counter and argument position live in Cranelift variables, so that most of them
//! end up in host registers. The generated code calls back for anything that involves
//! an engine, through the functions in `MmeJitRuntime`.
//!
//! Not everything can be translated. The caller falls back to the interpreters then.

use std::any::Any;
use std::collections::{HashMap, VecDeque};
use std::ffi::c_void;
use std::mem::{ManuallyDrop, offset_of};
use std::panic::{AssertUnwindSafe, catch_unwind, resume_unwind};
use std::ptr;
use std::sync::OnceLock;

use cranelift_codegen::ir::condcodes::{CondCode, IntCC};
use cranelift_codegen::ir::{self, AbiParam, InstBuilder, MemFlags, SigRef, Type, Value, types};
use cranelift_codegen::isa::OwnedTargetIsa;
use cranelift_codegen::settings::{self, Configurable};
use cranelift_frontend::{FunctionBuilder, FunctionBuilderContext, Variable};
use cranelift_jit::{JITBuilder, JITModule};
use cranelift_module::{Module, ModuleError, default_libcall_names};

use super::macro_compiled::{
    AluOp, CompareKind, MAX_STEPS, MacroCompiled, Op, Operand, StageBind, TMP_LAST, Terminator,
    UBO_SELECTOR, consume_arguments, send_word_arguments,
};
use super::mme2_interpreter::{
    MAX_MME2_STEPS, MME2_DRAM_COUNT, Mme2Inst, PRED_LANE_MASKS, alu_op, out_op, reg, sign_extend_13,
};
use super::{FifoWord, Mme2SharedState, Mme2Target};
use crate::memory::MemoryManager;
use crate::synchronization::SynchronizationManager;

/// Number of states of an `MMEv2` macro after which it is left to the interpreter.
const MAX_VLIW_STATES: usize = 1024;
/// Longest run of arguments that is written without the help of [`send_run`] if the
/// registers can be accessed directly.
const MAX_INLINE_RUN: u16 = 8;

/// Why a macro was not compiled.
#[derive(Debug, thiserror::Error)]
pub enum MmeJitError {
    /// Cranelift does not support the host.
    #[error("the host is not supported")]
    Host,
    /// The macro does something that is not translated.
    #[error("the macro is not supported: {0}")]
    Macro(&'static str),
    /// Cranelift failed.
    #[error(transparent)]
    Module(#[from] Box<ModuleError>),
}

impl From<ModuleError> for MmeJitError {
    fn from(error: ModuleError) -> Self {
        Self::Module(Box::new(error))
    }
}

/// Direct access to the registers of an engine, for native code to perform writes that
/// do no more than store the value and mark its state group dirty, and inline register
/// reads without calling back through the runtime.
#[derive(Debug, Clone, Copy)]
#[repr(C)]
pub struct RegisterWindow {
    registers: *mut i32,
    shadow: *mut i32,
    plain: *const u8,
    dirty_groups: *const u8,
    dirty_mask: *mut u64,
    count: u32,
    /// Byte offset of the single register with a read callback (e.g.
    /// `RENDER_ENABLE_CONDITION` = `0x1558`), or `-1` when all reads in
    /// `0..count` are plain register loads.
    read_callback_offset: i32,
}

impl RegisterWindow {
    /// Window without any registers.
    const EMPTY: Self = Self {
        registers: ptr::null_mut(),
        shadow: ptr::null_mut(),
        plain: ptr::null(),
        dirty_groups: ptr::null(),
        dirty_mask: ptr::null_mut(),
        count: 0,
        read_callback_offset: -1,
    };

    /// Creates a window to `count` registers.
    ///
    /// - `registers`: the registers.
    /// - `shadow`: shadow registers to store every value to as well, or null.
    /// - `plain`: nonzero for each register whose writes may bypass the engine in its
    ///   current mode.
    /// - `dirty_groups`: for each register, the bit to set in `dirty_mask` when its
    ///   value changes, plus one. Zero if there is none.
    ///
    /// # Safety
    ///
    /// All of these have to be valid for `count` elements, except for `dirty_mask`, which
    /// is a single one, and stay so until the engine is accessed in any other way.
    #[must_use]
    pub const unsafe fn new(
        registers: *mut i32,
        shadow: *mut i32,
        plain: *const u8,
        dirty_groups: *const u8,
        dirty_mask: *mut u64,
        count: u32,
    ) -> Self {
        Self {
            registers,
            shadow,
            plain,
            dirty_groups,
            dirty_mask,
            count,
            read_callback_offset: -1,
        }
    }

    /// Marks byte offset `offset` as having a custom read callback so inline
    /// JIT reads route that single offset through `IDeviceState::read`.
    #[inline]
    #[must_use]
    pub const fn with_read_callback_offset(mut self, offset: i32) -> Self {
        self.read_callback_offset = offset;
        self
    }
}

// ---------------------------------------------------------------------------
// Runtime
// ---------------------------------------------------------------------------

/// What generated code works with. It knows the offsets of the fields.
#[repr(C)]
pub struct MmeJitRuntime {
    /// `write(rt, byte_offset, value)`
    write: unsafe extern "C" fn(*mut Self, i32, i32),
    /// `read(rt, byte_offset) -> value`
    read: unsafe extern "C" fn(*mut Self, i32) -> i32,
    /// `send_run(rt, base_byte_offset, byte_increment, first_argument, count)`
    send_run: unsafe extern "C" fn(*mut Self, i32, i32, u64, i32),
    /// `load(rt) -> value`: next parameter of an `MMEv2` macro that uses DMA.
    load: unsafe extern "C" fn(*mut Self) -> u32,
    /// `dma_barrier(rt)`: `EXTENDED` operation.
    dma_barrier: unsafe extern "C" fn(*mut Self),
    /// `dram_write(rt, index, value)`
    dram_write: unsafe extern "C" fn(*mut Self, u32, u32),
    arguments: *const i32,
    argument_count: u64,
    /// Number of arguments that were fetched, valid once the macro returned.
    arguments_fetched: u64,
    dram: *mut u32,
    window: RegisterWindow,
    /// Always zero, to load from instead of something out of bounds.
    zero: u32,
    /// Whether the target has a register window.
    has_window: bool,
    /// The target, of the type that the functions above were instantiated for.
    target: *mut c_void,
    /// [`Mme2Context`], or null for `MMEv1`.
    mme2: *mut c_void,
    /// Panic that happened in one of the functions. They do nothing from then on.
    panic: Option<Box<dyn Any + Send>>,
}

/// State that only `MMEv2` macros have.
struct Mme2Context<'a> {
    shared: &'a mut Mme2SharedState,
    memory: Option<&'a MemoryManager>,
    sync: Option<&'a SynchronizationManager>,
    /// First parameter, until it is loaded. Only used by [`load_parameter`].
    arg0: Option<u32>,
    /// Words read by DMA that are to be loaded before the remaining parameters.
    dma_front: Vec<u32>,
}

/// Compiled macro: `entry(rt, arg0)`.
type Entry = unsafe extern "C" fn(*mut MmeJitRuntime, i32);

/// The target of a macro.
///
/// # Safety
///
/// `rt` has to point to a runtime made for a target of type `S`, and no other reference
/// to the target may be in use.
unsafe fn target<'a, S: Mme2Target>(rt: *mut MmeJitRuntime) -> &'a mut S {
    // SAFETY: Guaranteed by the caller.
    unsafe { &mut *(*rt).target.cast::<S>() }
}

/// The `MMEv2` state of a macro.
///
/// # Safety
///
/// `rt` has to point to the runtime of an `MMEv2` macro, and no other reference to the
/// context may be in use.
unsafe fn mme2_context<'a>(rt: *mut MmeJitRuntime) -> &'a mut Mme2Context<'a> {
    // SAFETY: Guaranteed by the caller.
    unsafe { &mut *(*rt).mme2.cast::<Mme2Context<'a>>() }
}

/// Runs what one of the functions in the runtime does. Panics must not get to the
/// generated code, so they are put aside until the macro is done.
///
/// # Safety
///
/// `rt` has to point to a runtime.
#[inline]
unsafe fn guard<T: Default>(rt: *mut MmeJitRuntime, f: impl FnOnce() -> T) -> T {
    // SAFETY: Guaranteed by the caller. There are no references to the field.
    let panic = unsafe { &mut (*rt).panic };
    if panic.is_some() {
        return T::default();
    }
    // What was interrupted is never used by this module again.
    catch_unwind(AssertUnwindSafe(f)).unwrap_or_else(|payload| {
        *panic = Some(payload);
        T::default()
    })
}

/// Renews the register window after the engine was accessed.
///
/// # Safety
///
/// Same as for [`target`].
#[inline]
unsafe fn renew_window<S: Mme2Target>(rt: *mut MmeJitRuntime) {
    // SAFETY: Guaranteed by the caller.
    unsafe {
        if (*rt).has_window {
            (*rt).window = target::<S>(rt)
                .register_window()
                .unwrap_or(RegisterWindow::EMPTY);
        }
    }
}

/// [`MmeJitRuntime::write`] for `MMEv1` macros.
unsafe extern "C" fn write_register<S: Mme2Target>(
    rt: *mut MmeJitRuntime,
    byte_off: i32,
    value: i32,
) {
    // SAFETY: Only called by generated code with the runtime it was given.
    unsafe {
        guard(rt, || {
            target::<S>(rt).write(byte_off, value);
            renew_window::<S>(rt);
        });
    }
}

/// [`MmeJitRuntime::write`] for `MMEv2` macros, which can use DMA.
unsafe extern "C" fn write_register_or_dma<S: Mme2Target>(
    rt: *mut MmeJitRuntime,
    byte_off: i32,
    value: i32,
) {
    // SAFETY: Only called by generated code with the runtime it was given.
    unsafe {
        guard(rt, || {
            let target = target::<S>(rt);
            let is_done = Mme2SharedState::is_dma_method(byte_off) && {
                let context = mme2_context(rt);
                context.shared.handle_dma_method(
                    byte_off,
                    value,
                    target,
                    context.memory,
                    context.sync,
                )
            };
            if !is_done {
                target.write(byte_off, value);
            }
            renew_window::<S>(rt);
        });
    }
}

unsafe extern "C" fn read_register<S: Mme2Target>(rt: *mut MmeJitRuntime, byte_off: i32) -> i32 {
    // SAFETY: Only called by generated code with the runtime it was given.
    // A shared reference avoids retagging `&mut S`, which would invalidate the
    // raw pointers in `(*rt).window`.
    unsafe { guard(rt, || (&*(*rt).target.cast::<S>()).read(byte_off)) }
}

unsafe extern "C" fn send_run<S: Mme2Target>(
    rt: *mut MmeJitRuntime,
    base_byte_off: i32,
    byte_incr: i32,
    first: u64,
    count: i32,
) {
    // SAFETY: Only called by generated code with the runtime it was given, whose
    // arguments are valid as long as the macro runs.
    unsafe {
        let arguments = std::slice::from_raw_parts((*rt).arguments, (*rt).argument_count as usize);
        guard(rt, || {
            send_word_arguments(
                target::<S>(rt),
                arguments,
                first as usize,
                base_byte_off,
                byte_incr,
                count as usize,
            );
            renew_window::<S>(rt);
        });
    }
}

unsafe extern "C" fn load_parameter(rt: *mut MmeJitRuntime) -> u32 {
    // SAFETY: Only called by generated code of `MMEv2` macros with the runtime it was
    // given, whose arguments are valid as long as the macro runs.
    unsafe {
        let context = mme2_context(rt);
        if let Some(word) = context.dma_front.pop().or_else(|| context.arg0.take()) {
            return word;
        }
        let index = (*rt).arguments_fetched;
        if index >= (*rt).argument_count {
            return 0;
        }
        (*rt).arguments_fetched = index + 1;
        *(*rt).arguments.add(index as usize) as u32
    }
}

unsafe extern "C" fn dma_barrier<S: Mme2Target>(rt: *mut MmeJitRuntime) {
    // SAFETY: Only called by generated code of `MMEv2` macros with the runtime it was
    // given.
    unsafe {
        guard(rt, || {
            let context = mme2_context(rt);
            context
                .shared
                .run_dma_barrier(target::<S>(rt), context.memory, &mut context.dma_front);
            renew_window::<S>(rt);
        });
    }
}

unsafe extern "C" fn dram_write(rt: *mut MmeJitRuntime, index: u32, value: u32) {
    // SAFETY: Only called by generated code of `MMEv2` macros with the runtime it was
    // given.
    unsafe { mme2_context(rt).shared.dram_write(index, value) }
}

/// Owns the memory of the generated code.
struct CodeMemory(ManuallyDrop<JITModule>);

impl Drop for CodeMemory {
    fn drop(&mut self) {
        // SAFETY: This is not used after being dropped, and neither is the code, which
        // only runs while its `MacroJit` is borrowed.
        unsafe { ManuallyDrop::take(&mut self.0).free_memory() }
    }
}

/// Macro compiled to native code.
pub struct MacroJit {
    entry: Entry,
    is_mme2: bool,
    _memory: CodeMemory,
}

// SAFETY: The module, which is what is not `Sync`, is not accessed until it is dropped.
unsafe impl Sync for MacroJit {}

impl MacroJit {
    /// Compiles an `MMEv1` macro.
    ///
    /// `direct_writes` is for targets with a [`RegisterWindow`]. The code works for any
    /// target regardless.
    ///
    /// # Errors
    ///
    /// Fails if the host is not supported.
    pub fn compile_mme1(program: &MacroCompiled, direct_writes: bool) -> Result<Self, MmeJitError> {
        Self::compile(false, |builder| {
            translate_mme1(Emitter::new(builder, direct_writes, false), program);
        })
    }

    /// Compiles the `MMEv2` macro at instruction `start` of `code`, and returns it with
    /// the range of words in `code` it depends on.
    ///
    /// # Errors
    ///
    /// Fails if the host or something the macro does is not supported.
    pub fn compile_mme2(
        code: &[i32],
        start: usize,
        direct_writes: bool,
    ) -> Result<(Self, std::ops::Range<usize>), MmeJitError> {
        let program = VliwProgram::decode(code, start)?;
        let words = program.words();
        let compiled = Self::compile(true, |builder| {
            VliwTranslator::new(Emitter::new(builder, direct_writes, true), &program).translate();
        })?;
        Ok((compiled, words))
    }

    fn compile(
        is_mme2: bool,
        translate: impl FnOnce(FunctionBuilder<'_>),
    ) -> Result<Self, MmeJitError> {
        let isa = host_isa().ok_or(MmeJitError::Host)?;
        let builder = JITBuilder::with_isa(isa.clone(), default_libcall_names());
        let mut memory = CodeMemory(ManuallyDrop::new(JITModule::new(builder)));
        let module = &mut *memory.0;

        let mut context = module.make_context();
        context.func.signature = module.make_signature();
        context.func.signature.params = vec![AbiParam::new(types::I64), AbiParam::new(types::I32)];
        let mut builder_context = FunctionBuilderContext::new();
        translate(FunctionBuilder::new(
            &mut context.func,
            &mut builder_context,
        ));

        let function = module.declare_anonymous_function(&context.func.signature)?;
        module.define_function(function, &mut context)?;
        module.finalize_definitions()?;
        let code = module.get_finalized_function(function);
        Ok(Self {
            // SAFETY: The code was generated with the signature of `Entry` and the
            // default calling convention of the host.
            entry: unsafe { std::mem::transmute::<*const u8, Entry>(code) },
            is_mme2,
            _memory: memory,
        })
    }

    /// Runs an `MMEv1` macro, removing the arguments it fetched from `fifo`.
    ///
    /// # Panics
    ///
    /// Panics if this is an `MMEv2` macro.
    pub fn execute_mme1<S: Mme2Target>(
        &self,
        fifo: &mut VecDeque<FifoWord>,
        state: &mut S,
        arg0: i32,
    ) {
        let mut stack = [0i32; 64];
        let fetched = if fifo.len() <= stack.len() {
            let len = fifo.len();
            for (dst, fw) in stack[..len].iter_mut().zip(fifo.iter()) {
                *dst = fw.word;
            }
            self.execute_mme1_slice(&stack[..len], state, arg0)
        } else {
            let heap: Vec<i32> = fifo.iter().map(|fw| fw.word).collect();
            self.execute_mme1_slice(&heap, state, arg0)
        };
        consume_arguments(fifo, fetched);
    }

    /// Runs an `MMEv1` macro directly over a raw word slice (zero `FifoWord`
    /// conversion or `VecDeque` traffic), returning the number of arguments
    /// fetched.
    ///
    /// # Panics
    ///
    /// Panics if this is an `MMEv2` macro.
    pub fn execute_mme1_slice<S: Mme2Target>(
        &self,
        arguments: &[i32],
        state: &mut S,
        arg0: i32,
    ) -> usize {
        assert!(!self.is_mme2);
        let window = state.register_window();
        let mut rt = MmeJitRuntime {
            write: write_register::<S>,
            read: read_register::<S>,
            send_run: send_run::<S>,
            load: load_parameter,
            dma_barrier: dma_barrier::<S>,
            dram_write,
            arguments: arguments.as_ptr(),
            argument_count: arguments.len() as u64,
            arguments_fetched: 0,
            dram: ptr::null_mut(),
            window: window.unwrap_or(RegisterWindow::EMPTY),
            zero: 0,
            has_window: window.is_some(),
            target: ptr::from_mut(state).cast(),
            mme2: ptr::null_mut(),
            panic: None,
        };
        // SAFETY: The code is alive, and so is everything in the runtime. The functions
        // are for `S`. An `MMEv1` macro does not call those that need `mme2`.
        unsafe { (self.entry)(&raw mut rt, arg0) };
        if let Some(panic) = rt.panic {
            resume_unwind(panic);
        }
        rt.arguments_fetched as usize
    }

    /// Runs an `MMEv2` macro, removing all arguments from `fifo`.
    ///
    /// # Panics
    ///
    /// Panics if this is an `MMEv1` macro.
    pub fn execute_mme2<S: Mme2Target>(
        &self,
        fifo: &mut VecDeque<FifoWord>,
        shared: &mut Mme2SharedState,
        state: &mut S,
        memory: Option<&MemoryManager>,
        sync: Option<&SynchronizationManager>,
        arg0: i32,
    ) {
        let mut stack = [0i32; 64];
        if fifo.len() <= stack.len() {
            let len = fifo.len();
            for (dst, fw) in stack[..len].iter_mut().zip(fifo.iter()) {
                *dst = fw.word;
            }
            self.execute_mme2_slice(&stack[..len], shared, state, memory, sync, arg0);
        } else {
            let heap: Vec<i32> = fifo.iter().map(|fw| fw.word).collect();
            self.execute_mme2_slice(&heap, shared, state, memory, sync, arg0);
        }
        fifo.clear();
    }

    /// Runs an `MMEv2` macro directly over a raw word slice (zero `FifoWord`
    /// conversion or `VecDeque` traffic).
    ///
    /// # Panics
    ///
    /// Panics if this is an `MMEv1` macro.
    #[allow(clippy::too_many_arguments)]
    pub fn execute_mme2_slice<S: Mme2Target>(
        &self,
        arguments: &[i32],
        shared: &mut Mme2SharedState,
        state: &mut S,
        memory: Option<&MemoryManager>,
        sync: Option<&SynchronizationManager>,
        arg0: i32,
    ) {
        assert!(self.is_mme2);
        let window = state.register_window();
        let mut dma_front = std::mem::take(&mut shared.scratch_dma_front);
        dma_front.clear();
        let dram = shared.dram.as_mut_ptr();
        let mut context = Mme2Context {
            shared,
            memory,
            sync,
            arg0: Some(arg0 as u32),
            dma_front,
        };
        let mut rt = MmeJitRuntime {
            write: write_register_or_dma::<S>,
            read: read_register::<S>,
            send_run: send_run::<S>,
            load: load_parameter,
            dma_barrier: dma_barrier::<S>,
            dram_write,
            arguments: arguments.as_ptr(),
            argument_count: arguments.len() as u64,
            arguments_fetched: 0,
            dram,
            window: window.unwrap_or(RegisterWindow::EMPTY),
            zero: 0,
            has_window: window.is_some(),
            target: ptr::from_mut(state).cast(),
            mme2: (&raw mut context).cast(),
            panic: None,
        };
        // SAFETY: The code is alive, and so is everything in the runtime. The functions
        // are for `S`.
        unsafe { (self.entry)(&raw mut rt, arg0) };
        context.shared.scratch_dma_front = context.dma_front;
        if let Some(panic) = rt.panic {
            resume_unwind(panic);
        }
    }
}

/// Code generator for the host, or `None` if there is none.
fn host_isa() -> Option<&'static OwnedTargetIsa> {
    static ISA: OnceLock<Option<OwnedTargetIsa>> = OnceLock::new();
    ISA.get_or_init(|| {
        // The generated code assumes the pointer size.
        if cfg!(not(target_pointer_width = "64")) {
            return None;
        }
        let mut flags = settings::builder();
        flags.set("opt_level", "speed").ok()?;
        flags.set("use_colocated_libcalls", "false").ok()?;
        flags.set("is_pic", "false").ok()?;
        let verify = if cfg!(debug_assertions) {
            "true"
        } else {
            "false"
        };
        flags.set("enable_verifier", verify).ok()?;
        cranelift_native::builder()
            .ok()?
            .finish(settings::Flags::new(flags))
            .ok()
    })
    .as_ref()
}

// ---------------------------------------------------------------------------
// Code common to both generations
// ---------------------------------------------------------------------------

/// Byte offset of a [`MmeJitRuntime`] field.
macro_rules! rt_offset {
    ($($field:tt)+) => {
        offset_of!(MmeJitRuntime, $($field)+) as i32
    };
}

/// Signatures of the functions in [`MmeJitRuntime`].
struct Signatures {
    write: SigRef,
    read: SigRef,
    send_run: SigRef,
    load: SigRef,
    dma_barrier: SigRef,
}

struct Emitter<'a> {
    b: FunctionBuilder<'a>,
    signatures: Signatures,
    /// Pointer to the runtime.
    rt: Value,
    arg0: Value,
    arguments: Value,
    argument_count: Value,
    /// Index of the next argument.
    next_argument: Variable,
    /// Instructions run so far, not counting those since the last jump.
    steps: Variable,
    /// Leaves the macro.
    exit: ir::Block,
    /// Whether to write registers without calling the engine where possible.
    direct_writes: bool,
    /// Whether some methods are DMA instead of registers.
    has_dma: bool,
}

impl<'a> Emitter<'a> {
    /// Starts a function, leaving the builder in its entry block.
    fn new(mut b: FunctionBuilder<'a>, direct_writes: bool, has_dma: bool) -> Self {
        let call_conv = b.func.signature.call_conv;
        let mut signature = |params: &[Type], result: Option<Type>| {
            let mut signature = ir::Signature::new(call_conv);
            signature.params.push(AbiParam::new(types::I64));
            signature
                .params
                .extend(params.iter().copied().map(AbiParam::new));
            signature.returns.extend(result.map(AbiParam::new));
            b.import_signature(signature)
        };
        let signatures = Signatures {
            write: signature(&[types::I32, types::I32], None),
            read: signature(&[types::I32], Some(types::I32)),
            send_run: signature(&[types::I32, types::I32, types::I64, types::I32], None),
            load: signature(&[], Some(types::I32)),
            dma_barrier: signature(&[], None),
        };

        let entry = b.create_block();
        b.append_block_params_for_function_params(entry);
        b.switch_to_block(entry);
        let (rt, arg0) = (b.block_params(entry)[0], b.block_params(entry)[1]);
        let flags = MemFlags::trusted();
        let arguments = b.ins().load(types::I64, flags, rt, rt_offset!(arguments));
        let argument_count = b
            .ins()
            .load(types::I64, flags, rt, rt_offset!(argument_count));
        let next_argument = b.declare_var(types::I64);
        let steps = b.declare_var(types::I32);
        let exit = b.create_block();

        let mut emitter = Self {
            b,
            signatures,
            rt,
            arg0,
            arguments,
            argument_count,
            next_argument,
            steps,
            exit,
            direct_writes,
            has_dma,
        };
        let zero = emitter.const64(0);
        emitter.b.def_var(next_argument, zero);
        let zero = emitter.const32(0);
        emitter.b.def_var(steps, zero);
        emitter
    }

    /// Emits the way out of the macro and completes the function.
    fn finish(mut self) {
        self.b.switch_to_block(self.exit);
        if !self.has_dma {
            let fetched = self.b.use_var(self.next_argument);
            self.b.ins().store(
                MemFlags::trusted(),
                fetched,
                self.rt,
                rt_offset!(arguments_fetched),
            );
        }
        self.b.ins().return_(&[]);
        self.b.seal_all_blocks();
        self.b.finalize();
    }

    /// Constants have to be zero extended.
    fn const32(&mut self, value: i32) -> Value {
        self.b.ins().iconst(types::I32, i64::from(value as u32))
    }

    fn const64(&mut self, value: i64) -> Value {
        self.b.ins().iconst(types::I64, value)
    }

    fn load_rt(&mut self, ty: Type, offset: i32) -> Value {
        self.b.ins().load(ty, MemFlags::trusted(), self.rt, offset)
    }

    /// Calls the function in the runtime at byte `offset`.
    fn call(&mut self, offset: i32, signature: SigRef, args: &[Value]) -> Option<Value> {
        let function = self.load_rt(types::I64, offset);
        let mut all_args = vec![self.rt];
        all_args.extend_from_slice(args);
        let call = self.b.ins().call_indirect(signature, function, &all_args);
        self.b.inst_results(call).first().copied()
    }

    /// Loads the `i32` at `base + index * 4`, or zero if `index` (an `i64`) is not below
    /// `count`.
    fn load_checked(&mut self, base: Value, address: Value, in_range: Value) -> Value {
        let address = self.b.ins().iadd(base, address);
        let zero = self.const64(i64::from(rt_offset!(zero)));
        let zero = self.b.ins().iadd(self.rt, zero);
        let address = self.b.ins().select(in_range, address, zero);
        self.b
            .ins()
            .load(types::I32, MemFlags::trusted(), address, 0)
    }

    /// Fetches the next argument, which is zero if there is none.
    fn fetch(&mut self) -> Value {
        let index = self.b.use_var(self.next_argument);
        let in_range = self
            .b
            .ins()
            .icmp(IntCC::UnsignedLessThan, index, self.argument_count);
        let two = self.const32(2);
        let address = self.b.ins().ishl(index, two);
        let value = self.load_checked(self.arguments, address, in_range);
        self.skip_arguments(1);
        value
    }

    fn skip_arguments(&mut self, count: i64) {
        let index = self.b.use_var(self.next_argument);
        let count = self.const64(count);
        let index = self.b.ins().iadd(index, count);
        self.b.def_var(self.next_argument, index);
    }

    /// Reads a register, using immediate displacements when `const_off` is a
    /// statically known non-negative 4-byte-aligned byte offset.
    fn read_maybe_const(&mut self, byte_off: Value, const_off: Option<i32>) -> Value {
        if !self.direct_writes {
            return self
                .call(rt_offset!(read), self.signatures.read, &[byte_off])
                .expect("the function returns a value");
        }

        let flags = MemFlags::trusted();
        let slow = self.b.create_block();
        let done = self.b.create_block();
        self.b.append_block_param(done, types::I32);
        self.b.set_cold_block(slow);

        let count = self.load_rt(types::I32, rt_offset!(window.count));
        let cb_off = self.load_rt(types::I32, rt_offset!(window.read_callback_offset));

        let value = if let Some(off) = const_off.filter(|&o| o >= 0 && (o & 3) == 0) {
            let idx = (off as u32) >> 2;
            let idx_val = self.const32(idx as i32);
            let in_range = self.b.ins().icmp(IntCC::UnsignedLessThan, idx_val, count);
            let not_cb = self.b.ins().icmp(IntCC::NotEqual, byte_off, cb_off);
            let allowed = self.b.ins().band(in_range, not_cb);
            self.branch_if(allowed, slow);

            let registers = self.load_rt(types::I64, rt_offset!(window.registers));
            self.b.ins().load(types::I32, flags, registers, off)
        } else {
            let two = self.const32(2);
            let index = self.b.ins().ushr(byte_off, two);
            let in_range = self.b.ins().icmp(IntCC::UnsignedLessThan, index, count);
            let not_cb = self.b.ins().icmp(IntCC::NotEqual, byte_off, cb_off);
            let allowed = self.b.ins().band(in_range, not_cb);
            self.branch_if(allowed, slow);

            let index64 = self.b.ins().uextend(types::I64, index);
            let index_bytes = self.b.ins().ishl(index64, two);
            let registers = self.load_rt(types::I64, rt_offset!(window.registers));
            let address = self.b.ins().iadd(registers, index_bytes);
            self.b.ins().load(types::I32, flags, address, 0)
        };
        self.b.ins().jump(done, &[ir::BlockArg::Value(value)]);

        self.b.switch_to_block(slow);
        let slow_val = self
            .call(rt_offset!(read), self.signatures.read, &[byte_off])
            .expect("the function returns a value");
        self.b.ins().jump(done, &[ir::BlockArg::Value(slow_val)]);

        self.b.switch_to_block(done);
        self.b.block_params(done)[0]
    }

    /// Writes a register, given its byte offset.
    fn write(&mut self, byte_off: Value, value: Value) {
        self.write_maybe_const(byte_off, None, value);
    }

    /// Writes a register, skipping runtime DMA checks and using immediate
    /// displacements when `const_off` is statically known.
    fn write_maybe_const(&mut self, byte_off: Value, const_off: Option<i32>, value: Value) {
        if !self.direct_writes {
            self.call(rt_offset!(write), self.signatures.write, &[byte_off, value]);
            return;
        }
        if self.has_dma {
            if let Some(off) = const_off {
                if Mme2SharedState::is_dma_method(off) {
                    self.call(rt_offset!(write), self.signatures.write, &[byte_off, value]);
                    return;
                }
            }
        }

        let flags = MemFlags::trusted();
        let slow = self.b.create_block();
        let done = self.b.create_block();
        self.b.set_cold_block(slow);

        let count = self.load_rt(types::I32, rt_offset!(window.count));
        if let Some(off) = const_off.filter(|&o| o >= 0 && (o & 3) == 0) {
            let idx = (off as u32) >> 2;
            let idx_val = self.const32(idx as i32);
            let allowed = self.b.ins().icmp(IntCC::UnsignedLessThan, idx_val, count);
            self.branch_if(allowed, slow);

            let plain_ptr = self.load_rt(types::I64, rt_offset!(window.plain));
            let plain = self.b.ins().load(types::I8, flags, plain_ptr, idx as i32);
            self.branch_if(plain, slow);

            let shadow = self.load_rt(types::I64, rt_offset!(window.shadow));
            self.if_then(shadow, |e| {
                e.b.ins().store(flags, value, shadow, off);
            });

            let registers = self.load_rt(types::I64, rt_offset!(window.registers));
            let old = self.b.ins().load(types::I32, flags, registers, off);
            let changed = self.b.ins().icmp(IntCC::NotEqual, old, value);
            self.branch_if(changed, done);
            self.b.ins().store(flags, value, registers, off);

            let groups = self.load_rt(types::I64, rt_offset!(window.dirty_groups));
            let group = self.b.ins().uload8(types::I64, flags, groups, idx as i32);
            self.branch_if(group, done);
            let one = self.const64(1);
            let bit = self.b.ins().isub(group, one);
            let bit = self.b.ins().ishl(one, bit);
            let mask_address = self.load_rt(types::I64, rt_offset!(window.dirty_mask));
            let mask = self.b.ins().load(types::I64, flags, mask_address, 0);
            let mask = self.b.ins().bor(mask, bit);
            self.b.ins().store(flags, mask, mask_address, 0);
            self.b.ins().jump(done, &[]);
        } else {
            // The window has no registers if the target has none.
            let two = self.const32(2);
            let index = self.b.ins().ushr(byte_off, two);
            let mut allowed = self.b.ins().icmp(IntCC::UnsignedLessThan, index, count);
            if self.has_dma && const_off.is_none() {
                // See `Mme2SharedState::is_dma_method`.
                let first = self.const32(0x550);
                let distance = self.b.ins().isub(byte_off, first);
                let last = self.const32(0x574 - 0x550);
                let is_register = self
                    .b
                    .ins()
                    .icmp(IntCC::UnsignedGreaterThan, distance, last);
                allowed = self.b.ins().band(allowed, is_register);
            }
            self.branch_if(allowed, slow);
            let index = self.b.ins().uextend(types::I64, index);
            let plain = self.load_rt(types::I64, rt_offset!(window.plain));
            let plain = self.b.ins().iadd(plain, index);
            let plain = self.b.ins().load(types::I8, flags, plain, 0);
            self.branch_if(plain, slow);

            let index_bytes = self.b.ins().ishl(index, two);
            let shadow = self.load_rt(types::I64, rt_offset!(window.shadow));
            self.if_then(shadow, |e| {
                let address = e.b.ins().iadd(shadow, index_bytes);
                e.b.ins().store(flags, value, address, 0);
            });

            let registers = self.load_rt(types::I64, rt_offset!(window.registers));
            let address = self.b.ins().iadd(registers, index_bytes);
            let old = self.b.ins().load(types::I32, flags, address, 0);
            let changed = self.b.ins().icmp(IntCC::NotEqual, old, value);
            self.branch_if(changed, done);
            self.b.ins().store(flags, value, address, 0);
            let groups = self.load_rt(types::I64, rt_offset!(window.dirty_groups));
            let group = self.b.ins().iadd(groups, index);
            let group = self.b.ins().uload8(types::I64, flags, group, 0);
            self.branch_if(group, done);
            let one = self.const64(1);
            let bit = self.b.ins().isub(group, one);
            let bit = self.b.ins().ishl(one, bit);
            let mask_address = self.load_rt(types::I64, rt_offset!(window.dirty_mask));
            let mask = self.b.ins().load(types::I64, flags, mask_address, 0);
            let mask = self.b.ins().bor(mask, bit);
            self.b.ins().store(flags, mask, mask_address, 0);
            self.b.ins().jump(done, &[]);
        }

        self.b.switch_to_block(slow);
        self.call(rt_offset!(write), self.signatures.write, &[byte_off, value]);
        self.b.ins().jump(done, &[]);
        self.b.switch_to_block(done);
    }

    /// Goes to `otherwise` if `condition` is zero.
    fn branch_if(&mut self, condition: Value, otherwise: ir::Block) {
        let next = self.b.create_block();
        self.b.ins().brif(condition, next, &[], otherwise, &[]);
        self.b.switch_to_block(next);
    }

    /// Emits `then` to run if `condition` is not zero.
    fn if_then(&mut self, condition: Value, then: impl FnOnce(&mut Self)) {
        let after = self.b.create_block();
        self.branch_if(condition, after);
        then(self);
        self.b.ins().jump(after, &[]);
        self.b.switch_to_block(after);
    }

    fn add_steps(&mut self, count: u32) {
        let steps = self.b.use_var(self.steps);
        let count = self.const32(count as i32);
        let steps = self.b.ins().iadd(steps, count);
        self.b.def_var(self.steps, steps);
    }

    /// Leaves the macro if it already ran `limit` instructions.
    fn check_steps(&mut self, limit: u32) {
        let steps = self.b.use_var(self.steps);
        let limit = self.const32(limit as i32);
        let in_limit = self.b.ins().icmp(IntCC::UnsignedLessThan, steps, limit);
        self.branch_if(in_limit, self.exit);
    }
}

// ---------------------------------------------------------------------------
// MMEv1
// ---------------------------------------------------------------------------

struct Mme1Translator<'a, 'p> {
    e: Emitter<'a>,
    program: &'p MacroCompiled,
    blocks: Vec<ir::Block>,
    /// `R1` to [`TMP_LAST`], in this order.
    regs: Vec<Variable>,
    method_addr: Variable,
    method_incr: Variable,
    /// Zero or one.
    carry: Variable,
}

fn translate_mme1(mut e: Emitter<'_>, program: &MacroCompiled) {
    let zero = e.const32(0);
    let mut variable = || {
        let variable = e.b.declare_var(types::I32);
        e.b.def_var(variable, zero);
        variable
    };
    let regs: Vec<Variable> = (1..=TMP_LAST).map(|_| variable()).collect();
    let (method_addr, method_incr, carry) = (variable(), variable(), variable());
    e.b.def_var(regs[0], e.arg0);
    let blocks: Vec<ir::Block> = program.blocks.iter().map(|_| e.b.create_block()).collect();
    e.b.ins().jump(blocks[0], &[]);

    let mut translator = Mme1Translator {
        e,
        program,
        blocks,
        regs,
        method_addr,
        method_incr,
        carry,
    };
    for index in 0..program.blocks.len() {
        translator.translate_block(index);
    }
    translator.e.finish();
}

impl Mme1Translator<'_, '_> {
    fn reg(&mut self, reg: u8) -> Value {
        if reg == 0 {
            self.e.const32(0)
        } else {
            self.e.b.use_var(self.regs[usize::from(reg) - 1])
        }
    }

    fn set_reg(&mut self, reg: u8, value: Value) {
        self.e.b.def_var(self.regs[usize::from(reg) - 1], value);
    }

    fn operand(&mut self, operand: Operand) -> Value {
        let imm = self.e.const32(operand.imm);
        if operand.reg == 0 {
            return imm;
        }
        let value = self.reg(operand.reg);
        if operand.imm == 0 {
            return value;
        }
        self.e.b.ins().iadd(value, imm)
    }

    /// Byte offset of the register of a method.
    fn byte_offset(&mut self, method: Value) -> Value {
        let two = self.e.const32(2);
        self.e.b.ins().ishl(method, two)
    }

    /// `((b >> right) & mask) << left`
    fn bitfield(&mut self, b: Value, right: Value, left: Value, mask: i32) -> Value {
        let mask = self.e.const32(mask);
        let ins = self.e.b.ins();
        let field = ins.ushr(b, right);
        let field = self.e.b.ins().band(field, mask);
        self.e.b.ins().ishl(field, left)
    }

    fn alu(&mut self, op: AluOp, a: Value, b: Value) -> Value {
        match op {
            AluOp::Add => {
                let sum = self.e.b.ins().iadd(a, b);
                let carry = self.e.b.ins().icmp(IntCC::UnsignedLessThan, sum, a);
                self.set_carry(carry);
                sum
            }
            AluOp::Subtract => {
                let carry = self.e.b.ins().icmp(IntCC::UnsignedGreaterThanOrEqual, a, b);
                self.set_carry(carry);
                self.e.b.ins().isub(a, b)
            }
            AluOp::AddWithCarry | AluOp::SubtractWithBorrow => {
                let carry = self.e.b.use_var(self.carry);
                let [a, b, carry] =
                    [a, b, carry].map(|value| self.e.b.ins().uextend(types::I64, value));
                let upper = self.e.const64(32);
                let zero = self.e.const64(0);
                let (wide, condition) = if op == AluOp::AddWithCarry {
                    let sum = self.e.b.ins().iadd(a, b);
                    (self.e.b.ins().iadd(sum, carry), IntCC::NotEqual)
                } else {
                    let one = self.e.const64(1);
                    let borrow = self.e.b.ins().isub(one, carry);
                    let difference = self.e.b.ins().isub(a, b);
                    (self.e.b.ins().isub(difference, borrow), IntCC::Equal)
                };
                let high = self.e.b.ins().ushr(wide, upper);
                let carry = self.e.b.ins().icmp(condition, high, zero);
                self.set_carry(carry);
                self.e.b.ins().ireduce(types::I32, wide)
            }
            AluOp::Xor => self.e.b.ins().bxor(a, b),
            AluOp::Or => self.e.b.ins().bor(a, b),
            AluOp::And => self.e.b.ins().band(a, b),
            AluOp::AndNot => self.e.b.ins().band_not(a, b),
            AluOp::NotAnd => {
                let and = self.e.b.ins().band(a, b);
                self.e.b.ins().bnot(and)
            }
        }
    }

    fn set_carry(&mut self, condition: Value) {
        let carry = self.e.b.ins().uextend(types::I32, condition);
        self.e.b.def_var(self.carry, carry);
    }

    fn set_method(&mut self, packed: Value) {
        let zero = self.e.const32(0);
        let mask = self.e.const32(0xfff);
        let addr = self.e.b.ins().band(packed, mask);
        self.e.b.def_var(self.method_addr, addr);
        let shift = self.e.const32(12);
        let incr = self.bitfield(packed, shift, zero, 0x3f);
        self.e.b.def_var(self.method_incr, incr);
    }

    fn send(&mut self, value: Value) {
        let addr = self.e.b.use_var(self.method_addr);
        let byte_off = self.byte_offset(addr);
        self.e.write(byte_off, value);
        let incr = self.e.b.use_var(self.method_incr);
        let addr = self.e.b.ins().iadd(addr, incr);
        self.e.b.def_var(self.method_addr, addr);
    }

    fn send_at(&mut self, byte_off: i32, value: Value) {
        let byte_off_val = self.e.const32(byte_off);
        self.e
            .write_maybe_const(byte_off_val, Some(byte_off), value);
    }

    fn translate_op(&mut self, op: Op) {
        match op {
            Op::Move { dst, val } => {
                let value = self.operand(val);
                self.set_reg(dst, value);
            }
            Op::Alu { op, dst, a, b } => {
                let (a, b) = (self.reg(a), self.reg(b));
                let result = self.alu(op, a, b);
                self.set_reg(dst, result);
            }
            Op::BitfieldReplace {
                dst,
                a,
                b,
                src_bit,
                dst_bit,
                mask,
            } => {
                let (a, b) = (self.reg(a), self.reg(b));
                let right = self.e.const32(i32::from(src_bit));
                let left = self.e.const32(i32::from(dst_bit));
                let field = self.bitfield(b, right, left, mask);
                let kept = self.e.const32(!mask.wrapping_shl(u32::from(dst_bit)));
                let kept = self.e.b.ins().band(a, kept);
                let result = self.e.b.ins().bor(kept, field);
                self.set_reg(dst, result);
            }
            Op::BitfieldExtractLslImm {
                dst,
                a,
                b,
                dst_bit,
                mask,
            } => {
                let (right, b) = (self.reg(a), self.reg(b));
                let left = self.e.const32(i32::from(dst_bit));
                let result = self.bitfield(b, right, left, mask);
                self.set_reg(dst, result);
            }
            Op::BitfieldExtractLslReg {
                dst,
                a,
                b,
                src_bit,
                mask,
            } => {
                let (left, b) = (self.reg(a), self.reg(b));
                let right = self.e.const32(i32::from(src_bit));
                let result = self.bitfield(b, right, left, mask);
                self.set_reg(dst, result);
            }
            Op::Read { dst, method } => {
                let value = self.read(method);
                self.set_reg(dst, value);
            }
            Op::Fetch { dst } => {
                let value = self.e.fetch();
                self.set_reg(dst, value);
            }
            Op::SetMethod { val } => {
                let packed = self.operand(val);
                self.set_method(packed);
            }
            Op::SetMethodState { addr, incr } => {
                let addr = self.e.const32(addr);
                self.e.b.def_var(self.method_addr, addr);
                let incr = self.e.const32(incr);
                self.e.b.def_var(self.method_incr, incr);
            }
            Op::Send { val } => {
                let value = self.operand(val);
                self.send(value);
            }
            Op::SendAt { byte_off, val } => {
                let value = self.operand(val);
                self.send_at(byte_off, value);
            }
            Op::FetchAndSendRun {
                base_byte_off,
                byte_incr,
                count,
            } => self.send_run(base_byte_off, byte_incr, count),
            Op::SetUboSelectorAndBind { index } => {
                let ubo = self.program.ubo_binds[usize::from(index)];
                for (byte_off, val) in UBO_SELECTOR.into_iter().zip(ubo.selector) {
                    let value = self.operand(val);
                    self.send_at(byte_off, value);
                }
                match ubo.bind {
                    StageBind::None => {}
                    StageBind::At { byte_off, val } => {
                        let value = self.operand(val);
                        self.send_at(byte_off, value);
                    }
                    StageBind::Dynamic { method, val } => {
                        let packed = self.operand(method);
                        self.set_method(packed);
                        let value = self.operand(val);
                        self.send(value);
                    }
                }
            }
        }
    }

    fn read(&mut self, method: Operand) -> Value {
        let const_off = if method.reg == 0 {
            Some(method.imm.wrapping_shl(2))
        } else {
            None
        };
        let byte_off = if let Some(off) = const_off {
            self.e.const32(off)
        } else {
            let method = self.operand(method);
            self.byte_offset(method)
        };
        self.e.read_maybe_const(byte_off, const_off)
    }

    fn send_run(&mut self, base_byte_off: i32, byte_incr: i32, count: u16) {
        if count == 1 || (self.e.direct_writes && count <= MAX_INLINE_RUN) {
            for index in 0..i32::from(count) {
                let value = self.e.fetch();
                let byte_off = base_byte_off.wrapping_add(byte_incr.wrapping_mul(index));
                self.send_at(byte_off, value);
            }
            return;
        }
        let base = self.e.const32(base_byte_off);
        let incr = self.e.const32(byte_incr);
        let first = self.e.b.use_var(self.e.next_argument);
        let run = self.e.const32(i32::from(count));
        self.e.call(
            rt_offset!(send_run),
            self.e.signatures.send_run,
            &[base, incr, first, run],
        );
        self.e.skip_arguments(i64::from(count));
    }

    fn translate_block(&mut self, index: usize) {
        let block = &self.program.blocks[index];
        self.e.b.switch_to_block(self.blocks[index]);
        for &op in &self.program.ops[block.start..block.end] {
            self.translate_op(op);
        }

        // Every loop has a jump to a block that is not after this one.
        let jumps_back = |targets: &[usize]| targets.iter().any(|&target| target <= index);
        match block.terminator {
            Terminator::Exit => {
                self.e.b.ins().jump(self.e.exit, &[]);
            }
            Terminator::Jump(target) => {
                self.e.add_steps(block.steps);
                if jumps_back(&[target]) {
                    self.e.check_steps(MAX_STEPS);
                }
                self.e.b.ins().jump(self.blocks[target], &[]);
            }
            Terminator::Branch {
                reg,
                on_not_zero,
                taken,
                fallthrough,
            } => {
                self.e.add_steps(block.steps);
                if jumps_back(&[taken, fallthrough]) {
                    self.e.check_steps(MAX_STEPS);
                }
                let value = self.reg(reg);
                self.branch(value, on_not_zero, taken, fallthrough);
            }
            Terminator::ReadScratchCompareExit {
                method,
                value,
                other,
                difference,
                kind,
                on_not_zero,
                taken,
                fallthrough,
            } => {
                let read = self.read(method);
                let compared = self.reg(other);
                let result = match kind {
                    CompareKind::Xor => self.e.b.ins().bxor(read, compared),
                    CompareKind::Subtract => self.e.b.ins().isub(read, compared),
                    CompareKind::SubtractReversed => self.e.b.ins().isub(compared, read),
                };
                self.set_reg(value, read);
                self.set_reg(difference, result);
                self.e.add_steps(block.steps);
                if jumps_back(&[taken, fallthrough]) {
                    self.e.check_steps(MAX_STEPS);
                }
                self.branch(result, on_not_zero, taken, fallthrough);
            }
        }
    }

    fn branch(&mut self, value: Value, on_not_zero: bool, taken: usize, fallthrough: usize) {
        let (if_not_zero, if_zero) = if on_not_zero {
            (taken, fallthrough)
        } else {
            (fallthrough, taken)
        };
        self.e.b.ins().brif(
            value,
            self.blocks[if_not_zero],
            &[],
            self.blocks[if_zero],
            &[],
        );
    }
}

// ---------------------------------------------------------------------------
// MMEv2
// ---------------------------------------------------------------------------

/// Everything apart from registers, Data RAM and the loop counter that decides how an
/// `MMEv2` macro goes on.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
struct VliwFlow {
    /// Instruction to run.
    ip: usize,
    /// Whether it is the last one.
    end_next: bool,
    /// Whether the first parameter was loaded.
    arg0_loaded: bool,
    /// First and last instruction of the hardware loop entered last, unless it is known
    /// to be over.
    hw_loop: Option<(usize, usize)>,
}

/// Operation of an instruction that decides where to go next.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Control {
    /// `JAL` by some distance.
    Jump { distance: usize },
    /// Conditional branch, which ends the macro if there is no target.
    Branch { target: Option<usize> },
    /// Hardware loop over the `span` instructions starting with this one.
    Loop { span: usize },
}

/// Ways to leave an instruction.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Outcome {
    Next,
    Jump(usize),
    BranchTaken(Option<usize>),
    LoopEntered { last: usize },
    LoopSkipped { target: usize },
}

/// Where to go for some [`Outcome`]. `None` ends the macro.
#[derive(Debug, Clone, Copy)]
struct Edge {
    /// Whether this is the end of a hardware loop.
    ends_loop: bool,
    /// Used at the end of a loop while the loop counter is not zero.
    repeat: Option<VliwFlow>,
    next: Option<VliwFlow>,
}

/// Whether a lane of an instruction runs.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Lane {
    Never,
    Always,
    /// Depends on whether the predicate register is zero.
    IfZero,
    IfNotZero,
}

#[derive(Debug, Clone, Copy)]
struct VliwInst {
    inst: Mme2Inst,
    loads: [bool; 2],
    /// `[alu0, alu1, out0, out1]`
    lanes: [Lane; 4],
    /// ALU lane and the control operation it does.
    control: Option<(usize, Control)>,
}

impl VliwInst {
    fn decode(words: &[i32]) -> Result<Self, MmeJitError> {
        let inst = Mme2Inst::decode(words[0] as u32, words[1] as u32, words[2] as u32);
        let [if_zero, if_not_zero] = PRED_LANE_MASKS[usize::from(inst.pred_mode & 0xf)];
        // Register `ZERO` and those that do not exist are zero.
        let always_zero = inst.pred == reg::ZERO || inst.pred > reg::LOAD1;
        let lanes = [0, 1, 2, 3].map(|lane| {
            let bit = 1 << lane;
            match (if_zero & bit != 0, if_not_zero & bit != 0) {
                (true, true) => Lane::Always,
                (false, false) => Lane::Never,
                (true, false) if always_zero => Lane::Always,
                (false, true) if always_zero => Lane::Never,
                (true, false) => Lane::IfZero,
                (false, true) => Lane::IfNotZero,
            }
        });

        let mut control = None;
        for (lane, alu) in inst.alu.iter().enumerate() {
            if lanes[lane] == Lane::Never {
                continue;
            }
            let imm = inst.imm[lane];
            let operation = match alu.op {
                alu_op::LOOP => Control::Loop {
                    span: usize::from(imm),
                },
                alu_op::JAL => Control::Jump {
                    distance: usize::from(imm & 0x7fff),
                },
                alu_op::BLT..=alu_op::BEQ => Control::Branch { target: None },
                _ => continue,
            };
            if control.replace((lane, operation)).is_some() {
                return Err(MmeJitError::Macro("two control operations at once"));
            }
        }
        Ok(Self {
            inst,
            loads: [
                inst.uses_reg(reg::LOAD0) || inst.uses_out(out_op::LOAD0),
                inst.uses_reg(reg::LOAD1) || inst.uses_out(out_op::LOAD1),
            ],
            lanes,
            control,
        })
    }

    /// All ways to leave the instruction at `ip`.
    fn outcomes(&self, ip: usize) -> Vec<Outcome> {
        let Some((lane, control)) = self.control else {
            return vec![Outcome::Next];
        };
        let mut outcomes = match control {
            Control::Jump { distance } => vec![Outcome::Jump(ip + distance)],
            Control::Branch { target } => vec![Outcome::BranchTaken(target)],
            Control::Loop { span } => vec![
                Outcome::LoopEntered {
                    last: (ip + span).saturating_sub(1),
                },
                Outcome::LoopSkipped { target: ip + span },
            ],
        };
        if self.lanes[lane] != Lane::Always || matches!(control, Control::Branch { .. }) {
            outcomes.push(Outcome::Next);
        }
        outcomes
    }
}

/// `MMEv2` macro with everything that is reachable.
struct VliwProgram {
    insts: HashMap<usize, VliwInst>,
    /// Every state, in an order where each one comes after one that leads to it, with
    /// the number of ways to get there.
    flows: Vec<(VliwFlow, u32)>,
    /// Number of instructions there are.
    total: usize,
    /// Whether there are parameters read by DMA.
    uses_dma_loads: bool,
}

impl VliwProgram {
    fn decode(code: &[i32], start: usize) -> Result<Self, MmeJitError> {
        let entry = VliwFlow {
            ip: start,
            end_next: false,
            arg0_loaded: false,
            hw_loop: None,
        };
        let mut program = Self {
            insts: HashMap::new(),
            flows: vec![(entry, 1)],
            total: code.len() / 3,
            uses_dma_loads: false,
        };
        if start >= program.total {
            return Err(MmeJitError::Macro("outside of the code"));
        }

        let mut indices = HashMap::from([(entry, 0)]);
        let mut next = 0;
        while let Some(&(flow, _)) = program.flows.get(next) {
            next += 1;
            let ip = flow.ip;
            if !program.insts.contains_key(&ip) {
                let mut inst = VliwInst::decode(&code[ip * 3..ip * 3 + 3])?;
                if let Some((lane, Control::Branch { target })) = &mut inst.control {
                    let offset = sign_extend_13(inst.inst.imm[*lane]);
                    // This distance means the end of the macro.
                    *target = if offset as u16 == 0xf000 {
                        None
                    } else {
                        ip.checked_add_signed(offset as isize)
                    };
                }
                program.uses_dma_loads |= (0..2).any(|lane| {
                    inst.inst.alu[lane].op == alu_op::EXTENDED && inst.lanes[lane] != Lane::Never
                });
                program.insts.insert(ip, inst);
            }

            let inst = &program.insts[&ip];
            for outcome in inst.outcomes(ip) {
                let edge = program.edge(flow, inst, outcome);
                for target in [edge.repeat, edge.next].into_iter().flatten() {
                    if let Some(&index) = indices.get(&target) {
                        let (_, ways): &mut (VliwFlow, u32) = &mut program.flows[index];
                        *ways += 1;
                    } else {
                        if program.flows.len() >= MAX_VLIW_STATES {
                            return Err(MmeJitError::Macro("too large"));
                        }
                        indices.insert(target, program.flows.len());
                        program.flows.push((target, 1));
                    }
                }
            }
        }
        Ok(program)
    }

    /// Words of the code that the program was decoded from, including gaps.
    fn words(&self) -> std::ops::Range<usize> {
        let first = self.insts.keys().min().copied().unwrap_or(0);
        let last = self.insts.keys().max().copied().unwrap_or(0);
        first * 3..(last + 1) * 3
    }

    fn edge(&self, flow: VliwFlow, inst: &VliwInst, outcome: Outcome) -> Edge {
        const END: Edge = Edge {
            ends_loop: false,
            repeat: None,
            next: None,
        };
        if flow.end_next {
            return END;
        }
        let mut hw_loop = flow.hw_loop;
        let target = match outcome {
            Outcome::Next => flow.ip + 1,
            Outcome::Jump(target) | Outcome::LoopSkipped { target } => target,
            Outcome::BranchTaken(Some(target)) => target,
            Outcome::BranchTaken(None) => return END,
            Outcome::LoopEntered { last } => {
                hw_loop = Some((flow.ip, last));
                flow.ip + 1
            }
        };

        let at = |ip, hw_loop| {
            (ip < self.total).then_some(VliwFlow {
                ip,
                // A branch that is taken cancels the end of the macro.
                end_next: inst.inst.end_next && !matches!(outcome, Outcome::BranchTaken(_)),
                arg0_loaded: flow.arg0_loaded || inst.loads != [false; 2],
                hw_loop,
            })
        };
        match hw_loop {
            Some((first, last)) if last == flow.ip => Edge {
                ends_loop: true,
                repeat: at(first + 1, hw_loop),
                next: at(target, None),
            },
            _ => Edge {
                ends_loop: false,
                repeat: None,
                next: at(target, hw_loop),
            },
        }
    }
}

struct VliwTranslator<'a, 'p> {
    e: Emitter<'a>,
    program: &'p VliwProgram,
    dram: Value,
    /// Blocks by state, with the number of ways to get there.
    blocks: HashMap<VliwFlow, (ir::Block, u32)>,
    /// Number of instructions since the last state with more than one way to get there,
    /// for those with only one.
    depths: HashMap<VliwFlow, u32>,
    regs: Vec<Variable>,
    alu_results: [Variable; 2],
    carry: Variable,
    /// Byte offset of the current method, and its increment in bytes.
    method: Variable,
    method_incr: Variable,
    loop_count: Variable,
}

/// Values an instruction works with.
struct VliwValues {
    loads: [Option<Value>; 2],
    /// Whether the predicate register is not zero, if that matters.
    predicate: Option<Value>,
}

impl<'a, 'p> VliwTranslator<'a, 'p> {
    fn new(mut e: Emitter<'a>, program: &'p VliwProgram) -> Self {
        let dram = e.load_rt(types::I64, rt_offset!(dram));
        let zero = e.const32(0);
        let mut variable = || {
            let variable = e.b.declare_var(types::I32);
            e.b.def_var(variable, zero);
            variable
        };
        Self {
            regs: (0..=reg::R23).map(|_| variable()).collect(),
            alu_results: [variable(), variable()],
            carry: variable(),
            method: variable(),
            method_incr: variable(),
            loop_count: variable(),
            blocks: program
                .flows
                .iter()
                .map(|&(flow, ways)| (flow, (e.b.create_block(), ways)))
                .collect(),
            depths: HashMap::new(),
            e,
            program,
            dram,
        }
    }

    fn translate(mut self) {
        let (entry, _) = self.program.flows[0];
        self.e.b.ins().jump(self.blocks[&entry].0, &[]);
        for &(flow, ways) in &self.program.flows {
            self.e.b.switch_to_block(self.blocks[&flow].0);
            if ways > 1 {
                self.e.check_steps(MAX_MME2_STEPS);
            }
            let depth = self.depths.get(&flow).copied().unwrap_or(0) + 1;
            self.translate_inst(flow, &self.program.insts[&flow.ip], depth);
        }
        self.e.finish();
    }

    /// Continues with `flow`, `depth` instructions after the last merge of ways.
    fn jump(&mut self, flow: Option<VliwFlow>, depth: u32) {
        let Some(flow) = flow else {
            self.e.b.ins().jump(self.e.exit, &[]);
            return;
        };
        let (block, ways) = self.blocks[&flow];
        if ways > 1 {
            self.e.add_steps(depth);
        } else {
            self.depths.insert(flow, depth);
        }
        self.e.b.ins().jump(block, &[]);
    }

    fn follow(&mut self, edge: Edge, depth: u32) {
        if edge.ends_loop {
            let count = self.e.b.use_var(self.loop_count);
            let over = self.e.b.create_block();
            self.e.branch_if(count, over);
            let one = self.e.const32(1);
            let count = self.e.b.ins().isub(count, one);
            self.e.b.def_var(self.loop_count, count);
            self.jump(edge.repeat, depth);
            self.e.b.switch_to_block(over);
        }
        self.jump(edge.next, depth);
    }

    /// Value of a source register. `lane` selects the immediate.
    fn source(&mut self, inst: &Mme2Inst, values: &VliwValues, lane: usize, src: u8) -> Value {
        match src {
            0..=reg::R23 => self.e.b.use_var(self.regs[usize::from(src)]),
            reg::IMM => self.e.const32(i32::from(inst.imm[lane] as i16)),
            reg::IMMPAIR => self.e.const32(i32::from(inst.imm[1 - lane] as i16)),
            reg::IMM32 => self.imm32(inst),
            reg::LOAD0 | reg::LOAD1 => {
                values.loads[usize::from(src - reg::LOAD0)].expect("loaded if used")
            }
            _ => self.e.const32(0),
        }
    }

    /// Compile-time constant value of a source register, if statically known.
    fn const_src(&self, inst: &Mme2Inst, lane: usize, src: u8) -> Option<u32> {
        match src {
            0..=reg::R23 | reg::LOAD0 | reg::LOAD1 => None,
            reg::IMM => Some(i32::from(inst.imm[lane] as i16) as u32),
            reg::IMMPAIR => Some(i32::from(inst.imm[1 - lane] as i16) as u32),
            reg::IMM32 => Some((u32::from(inst.imm[0]) << 16) | u32::from(inst.imm[1])),
            _ => Some(0),
        }
    }

    fn imm32(&mut self, inst: &Mme2Inst) -> Value {
        self.e
            .const32(i32::from(inst.imm[0]) << 16 | i32::from(inst.imm[1]))
    }

    /// Value of an output selector.
    fn output(&mut self, inst: &Mme2Inst, values: &VliwValues, selector: u8) -> Value {
        match selector {
            out_op::ALU0 => self.e.b.use_var(self.alu_results[0]),
            out_op::ALU1 => self.e.b.use_var(self.alu_results[1]),
            out_op::LOAD0 => values.loads[0].expect("loaded if used"),
            out_op::LOAD1 => values.loads[1].expect("loaded if used"),
            out_op::IMM0 => self.e.const32(i32::from(inst.imm[0])),
            out_op::IMM1 => self.e.const32(i32::from(inst.imm[1])),
            out_op::IMMHIGH0 => self.e.const32(i32::from(inst.imm[0] >> 12)),
            out_op::IMMHIGH1 => self.e.const32(i32::from(inst.imm[1] >> 12)),
            out_op::IMM32 => self.imm32(inst),
            _ => self.e.const32(0),
        }
    }

    fn load(&mut self, arg0_loaded: bool) -> Value {
        if self.program.uses_dma_loads {
            self.e
                .call(rt_offset!(load), self.e.signatures.load, &[])
                .expect("the function returns a value")
        } else if arg0_loaded {
            self.e.fetch()
        } else {
            self.e.arg0
        }
    }

    /// `new` if the lane runs, or else `old`.
    fn select(&mut self, lane: Lane, values: &VliwValues, new: Value, old: Variable) -> Value {
        let (if_not_zero, if_zero) = match lane {
            Lane::Always | Lane::Never => return new,
            Lane::IfNotZero => (new, self.e.b.use_var(old)),
            Lane::IfZero => (self.e.b.use_var(old), new),
        };
        let predicate = values.predicate.expect("the lane depends on it");
        self.e.b.ins().select(predicate, if_not_zero, if_zero)
    }

    /// Value that is not zero if the lane runs. `None` if it always does.
    fn condition(&mut self, lane: Lane, values: &VliwValues) -> Option<Value> {
        let predicate = values.predicate;
        match lane {
            Lane::Always | Lane::Never => None,
            Lane::IfNotZero => predicate,
            Lane::IfZero => {
                let zero = self.e.b.ins().iconst(types::I8, 0);
                let predicate = predicate.expect("the lane depends on it");
                Some(self.e.b.ins().icmp(IntCC::Equal, predicate, zero))
            }
        }
    }

    /// Emits `then` to run if the lane does.
    fn if_lane(&mut self, lane: Lane, values: &VliwValues, then: impl FnOnce(&mut Self)) {
        let Some(condition) = self.condition(lane, values) else {
            then(self);
            return;
        };
        let after = self.e.b.create_block();
        self.e.branch_if(condition, after);
        then(self);
        self.e.b.ins().jump(after, &[]);
        self.e.b.switch_to_block(after);
    }

    fn translate_inst(&mut self, flow: VliwFlow, vliw: &VliwInst, depth: u32) {
        let inst = &vliw.inst;
        let mut arg0_loaded = flow.arg0_loaded;
        let loads = vliw.loads.map(|used| {
            used.then(|| {
                let value = self.load(arg0_loaded);
                arg0_loaded = true;
                value
            })
        });
        let mut values = VliwValues {
            loads,
            predicate: None,
        };
        if vliw
            .lanes
            .iter()
            .any(|lane| matches!(lane, Lane::IfZero | Lane::IfNotZero))
        {
            // Without a lane, the immediate is that of the first one.
            let predicate = self.source(inst, &values, 0, inst.pred);
            let zero = self.e.const32(0);
            values.predicate = Some(self.e.b.ins().icmp(IntCC::NotEqual, predicate, zero));
        }

        // Both lanes read the registers as they were before the instruction, so the
        // results are only assigned once both are done.
        let mut results = [None; 2];
        let mut operands = None;
        for index in 0..2 {
            let lane = vliw.lanes[index];
            if lane == Lane::Never {
                continue;
            }
            let (result, carry) = if inst.is_lane_idle(index) {
                let zero = self.e.const32(0);
                (zero, Some(zero))
            } else {
                let [x, y] = inst.alu[index]
                    .src
                    .map(|src| self.source(inst, &values, index, src));
                if vliw.control.is_some_and(|(lane, _)| lane == index) {
                    operands = Some((x, y));
                }
                self.translate_alu(vliw, index, &values, x, y)
            };
            let stored = self.select(lane, &values, result, self.alu_results[index]);
            self.e.b.def_var(self.alu_results[index], stored);
            if let Some(carry) = carry {
                let carry = self.select(lane, &values, carry, self.carry);
                self.e.b.def_var(self.carry, carry);
            }
            results[index] = Some(result);
        }
        for (index, result) in results.into_iter().enumerate() {
            let dst = inst.alu[index].dst;
            if let Some(result) = result.filter(|_| dst <= reg::R23) {
                let variable = self.regs[usize::from(dst)];
                let value = self.select(vliw.lanes[index], &values, result, variable);
                self.e.b.def_var(variable, value);
            }
        }

        for (index, out) in inst.out.iter().enumerate() {
            let lane = vliw.lanes[index + 2];
            if lane == Lane::Never || (out.mthd == out_op::NONE && out.emit == out_op::NONE) {
                continue;
            }
            self.if_lane(lane, &values, |t| {
                let const_off = match out.mthd {
                    out_op::IMM0 => Some(i32::from(inst.imm[0] & 0xfff) << 2),
                    out_op::IMM1 => Some(i32::from(inst.imm[1] & 0xfff) << 2),
                    out_op::IMMHIGH0 => Some(i32::from((inst.imm[0] >> 12) & 0xfff) << 2),
                    out_op::IMMHIGH1 => Some(i32::from((inst.imm[1] >> 12) & 0xfff) << 2),
                    out_op::IMM32 => Some(i32::from(inst.imm[1] & 0xfff) << 2),
                    _ => None,
                };
                if out.mthd != out_op::NONE {
                    let method = t.output(inst, &values, out.mthd);
                    t.set_method(method);
                }
                if out.emit != out_op::NONE {
                    let value = t.output(inst, &values, out.emit);
                    t.emit_with_const(value, const_off);
                }
            });
        }

        self.translate_control(flow, vliw, &values, operands, depth);
    }

    fn set_method(&mut self, packed: Value) {
        let [address_mask, two, ten, incr_mask] =
            [0xfff, 2, 10, 0xf << 2].map(|value| self.e.const32(value));
        let address = self.e.b.ins().band(packed, address_mask);
        let address = self.e.b.ins().ishl(address, two);
        self.e.b.def_var(self.method, address);
        let incr = self.e.b.ins().ushr(packed, ten);
        let incr = self.e.b.ins().band(incr, incr_mask);
        self.e.b.def_var(self.method_incr, incr);
    }

    fn emit_with_const(&mut self, value: Value, const_off: Option<i32>) {
        let method = self.e.b.use_var(self.method);
        self.e.write_maybe_const(method, const_off, value);
        let incr = self.e.b.use_var(self.method_incr);
        let method = self.e.b.ins().iadd(method, incr);
        let mask = self.e.const32(0xffff);
        let method = self.e.b.ins().band(method, mask);
        self.e.b.def_var(self.method, method);
    }

    /// Translates an operation and returns its result, and the new carry if it sets that.
    fn translate_alu(
        &mut self,
        vliw: &VliwInst,
        index: usize,
        values: &VliwValues,
        x: Value,
        y: Value,
    ) -> (Value, Option<Value>) {
        let op = vliw.inst.alu[index].op;
        match op {
            alu_op::ADD => {
                let sum = self.e.b.ins().iadd(x, y);
                let carry = self.e.b.ins().icmp(IntCC::UnsignedLessThan, sum, x);
                (sum, Some(self.e.b.ins().uextend(types::I32, carry)))
            }
            alu_op::SUB => {
                let difference = self.e.b.ins().isub(x, y);
                let borrow = self.e.b.ins().icmp(IntCC::UnsignedLessThan, x, y);
                (difference, Some(self.e.b.ins().uextend(types::I32, borrow)))
            }
            alu_op::MUL | alu_op::MULU => {
                let wide = [x, y].map(|value| {
                    if op == alu_op::MUL {
                        self.e.b.ins().sextend(types::I64, value)
                    } else {
                        self.e.b.ins().uextend(types::I64, value)
                    }
                });
                let product = self.e.b.ins().imul(wide[0], wide[1]);
                let upper = self.e.const64(32);
                let high = self.e.b.ins().ushr(product, upper);
                let low = self.e.b.ins().ireduce(types::I32, product);
                (low, Some(self.e.b.ins().ireduce(types::I32, high)))
            }
            alu_op::EXTENDED => {
                self.if_lane(vliw.lanes[index], values, |t| {
                    t.e.call(rt_offset!(dma_barrier), t.e.signatures.dma_barrier, &[]);
                });
                (self.e.const32(0), None)
            }
            alu_op::DWRITE => {
                self.if_lane(vliw.lanes[index], values, |t| t.write_dram(x, y));
                (self.e.const32(0), None)
            }
            _ => (self.translate_pure_alu(vliw, index, x, y), None),
        }
    }

    /// Translates an operation that does nothing but compute its result.
    fn translate_pure_alu(&mut self, vliw: &VliwInst, index: usize, x: Value, y: Value) -> Value {
        let alu = vliw.inst.alu[index];
        match alu.op {
            alu_op::ADDC => {
                let carry = self.e.b.use_var(self.carry);
                let sum = self.e.b.ins().iadd(x, y);
                self.e.b.ins().iadd(sum, carry)
            }
            alu_op::SUBB => {
                let borrow = self.e.b.use_var(self.carry);
                let difference = self.e.b.ins().isub(x, y);
                self.e.b.ins().isub(difference, borrow)
            }
            alu_op::MULH => self.e.b.use_var(self.carry),
            alu_op::CLZ => self.e.b.ins().clz(x),
            alu_op::SLL => self.e.b.ins().ishl(x, y),
            alu_op::SRL => self.e.b.ins().ushr(x, y),
            alu_op::SRA => self.e.b.ins().sshr(x, y),
            alu_op::AND => self.e.b.ins().band(x, y),
            alu_op::NAND => {
                let and = self.e.b.ins().band(x, y);
                self.e.b.ins().bnot(and)
            }
            alu_op::OR => self.e.b.ins().bor(x, y),
            alu_op::XOR => self.e.b.ins().bxor(x, y),
            alu_op::MERGE => self.merge(vliw.inst.imm[index], x, y),
            alu_op::SLT..=alu_op::SEQ => {
                let condition = compare(alu.op).expect("is a comparison");
                let holds = self.e.b.ins().icmp(condition, x, y);
                // All bits set if it holds.
                self.e.b.ins().bmask(types::I32, holds)
            }
            alu_op::STATE => {
                let const_off = self
                    .const_src(&vliw.inst, index, alu.src[0])
                    .zip(self.const_src(&vliw.inst, index, alu.src[1]))
                    .map(|(a, b)| ((a.wrapping_add(b) & 0xffff) << 2) as i32);
                let byte_off = if let Some(off) = const_off {
                    self.e.const32(off)
                } else {
                    let method = self.e.b.ins().iadd(x, y);
                    let mask = self.e.const32(0xffff);
                    let method = self.e.b.ins().band(method, mask);
                    let two = self.e.const32(2);
                    self.e.b.ins().ishl(method, two)
                };
                self.e.read_maybe_const(byte_off, const_off)
            }
            alu_op::DREAD => {
                let count = self.e.const32(MME2_DRAM_COUNT as i32);
                let in_range = self.e.b.ins().icmp(IntCC::UnsignedLessThan, x, count);
                let address = self.dram_offset(x);
                self.e.load_checked(self.dram, address, in_range)
            }
            // Control operations have no result, which means zero.
            _ => self.e.const32(0),
        }
    }

    /// Replaces a bitfield of `x` with one of `y`.
    fn merge(&mut self, imm: u16, x: Value, y: Value) -> Value {
        let dst_pos = i32::from((imm >> 10) & 0x3f);
        let bits = i32::from((imm >> 5) & 0x1f);
        let src_pos = i32::from(imm & 0x1f);
        if dst_pos >= 32 {
            return x;
        }
        let mask = (1i32 << bits).wrapping_sub(1);
        let [kept, mask, src_pos, dst_pos] =
            [!(mask << dst_pos), mask, src_pos, dst_pos].map(|value| self.e.const32(value));
        let field = self.e.b.ins().ushr(y, src_pos);
        let field = self.e.b.ins().band(field, mask);
        let field = self.e.b.ins().ishl(field, dst_pos);
        let kept = self.e.b.ins().band(x, kept);
        self.e.b.ins().bor(kept, field)
    }

    /// Byte offset of a word in Data RAM.
    fn dram_offset(&mut self, index: Value) -> Value {
        let two = self.e.const32(2);
        let index = self.e.b.ins().uextend(types::I64, index);
        self.e.b.ins().ishl(index, two)
    }

    fn write_dram(&mut self, index: Value, value: Value) {
        // Writing the grid of an indirect dispatch has consequences, see
        // `Mme2SharedState::dram_write`.
        let [count, grid, grid_len] =
            [MME2_DRAM_COUNT as i32, 0x20, 3].map(|value| self.e.const32(value));
        let in_range = self.e.b.ins().icmp(IntCC::UnsignedLessThan, index, count);
        let distance = self.e.b.ins().isub(index, grid);
        let not_grid = self
            .e
            .b
            .ins()
            .icmp(IntCC::UnsignedGreaterThanOrEqual, distance, grid_len);
        let direct = self.e.b.ins().band(in_range, not_grid);

        let slow = self.e.b.create_block();
        let done = self.e.b.create_block();
        self.e.b.set_cold_block(slow);
        self.e.branch_if(direct, slow);
        let offset = self.dram_offset(index);
        let address = self.e.b.ins().iadd(self.dram, offset);
        self.e.b.ins().store(MemFlags::trusted(), value, address, 0);
        self.e.b.ins().jump(done, &[]);
        self.e.b.switch_to_block(slow);
        // Same signature as that of a register write.
        self.e.call(
            rt_offset!(dram_write),
            self.e.signatures.write,
            &[index, value],
        );
        self.e.b.ins().jump(done, &[]);
        self.e.b.switch_to_block(done);
    }

    /// Goes on with the next instruction. `operands` are those of the control operation.
    fn translate_control(
        &mut self,
        flow: VliwFlow,
        vliw: &VliwInst,
        values: &VliwValues,
        operands: Option<(Value, Value)>,
        depth: u32,
    ) {
        let program = self.program;
        let edge = |outcome| program.edge(flow, vliw, outcome);
        let next = edge(Outcome::Next);
        let (Some((lane, control)), Some((x, y)), false) = (vliw.control, operands, flow.end_next)
        else {
            self.follow(next, depth);
            return;
        };

        // Leave the instruction as usual if the lane does not run.
        let runs = self.condition(vliw.lanes[lane], values);
        let not_taken = self.e.b.create_block();
        if let Some(runs) = runs {
            self.e.branch_if(runs, not_taken);
        }
        let mut needs_not_taken = runs.is_some();
        match control {
            Control::Jump { distance } => {
                self.follow(edge(Outcome::Jump(flow.ip + distance)), depth);
            }
            Control::Branch { target } => {
                let expected = (vliw.inst.imm[lane] & 0x8000) != 0;
                let condition = compare(vliw.inst.alu[lane].op).expect("is a comparison");
                let condition = if expected {
                    condition
                } else {
                    condition.complement()
                };
                let taken = self.e.b.ins().icmp(condition, x, y);
                self.e.branch_if(taken, not_taken);
                self.follow(edge(Outcome::BranchTaken(target)), depth);
                needs_not_taken = true;
            }
            Control::Loop { span } => {
                let mask = self.e.const32(0xffff);
                let count = self.e.b.ins().band(x, mask);
                let skipped = self.e.b.create_block();
                self.e.branch_if(count, skipped);
                let one = self.e.const32(1);
                let count = self.e.b.ins().isub(count, one);
                self.e.b.def_var(self.loop_count, count);
                let last = (flow.ip + span).saturating_sub(1);
                self.follow(edge(Outcome::LoopEntered { last }), depth);
                self.e.b.switch_to_block(skipped);
                let target = flow.ip + span;
                self.follow(edge(Outcome::LoopSkipped { target }), depth);
            }
        }
        // The builder does not mind unused blocks that are never switched to.
        if needs_not_taken {
            self.e.b.switch_to_block(not_taken);
            self.follow(next, depth);
        }
    }
}

/// Condition that a comparison or branch checks.
const fn compare(op: u8) -> Option<IntCC> {
    Some(match op {
        alu_op::SLT | alu_op::BLT => IntCC::SignedLessThan,
        alu_op::SLTU | alu_op::BLTU => IntCC::UnsignedLessThan,
        alu_op::SLE | alu_op::BLE => IntCC::SignedLessThanOrEqual,
        alu_op::SLEU | alu_op::BLEU => IntCC::UnsignedLessThanOrEqual,
        alu_op::SEQ | alu_op::BEQ => IntCC::Equal,
        _ => return None,
    })
}

#[cfg(test)]
pub(super) mod tests {
    use std::fmt::Debug;

    use ryujinx_graphics_device::IDeviceState;

    use super::*;
    use crate::engine::mme::macro_compiled::tests::{
        NOP, R0, Random, Recorder, arg0_for, arguments, branch, exit, for_random_macros,
        for_sample_macros, fuzz_count, imm_op, method,
    };
    use crate::engine::mme::mme2_interpreter::execute_mme2_limited;
    use crate::engine::mme::mme2_interpreter::tests::{FIFOED_VA, fifoed_memory};
    use crate::engine::mme::{IMacroEE, MacroInterpreter};

    const REGISTERS: usize = 0x4400;

    /// Engine in miniature: most registers are plain, the others have side effects.
    #[derive(Debug, Clone)]
    struct Engine {
        registers: Vec<i32>,
        shadow: Vec<i32>,
        shadow_enabled: bool,
        plain: Vec<u8>,
        dirty_groups: Vec<u8>,
        dirty_mask: u64,
        /// Writes with side effects, and what was dirty by then.
        events: Vec<(i32, i32, u64)>,
        /// Whether to let macros access the registers.
        has_window: bool,
        /// Writes without side effects that still went through `write`.
        plain_writes: usize,
    }

    impl PartialEq for Engine {
        fn eq(&self, other: &Self) -> bool {
            self.registers == other.registers
                && self.shadow == other.shadow
                && self.dirty_mask == other.dirty_mask
                && self.events == other.events
        }
    }

    impl Engine {
        fn new(seed: u32) -> Self {
            let mut random = Random(u64::from(seed) | 1 << 40);
            Self {
                registers: (0..REGISTERS).map(|_| random.value()).collect(),
                shadow: vec![0; REGISTERS],
                shadow_enabled: false,
                plain: (0..REGISTERS)
                    .map(|_| u8::from(random.below(8) != 0))
                    .collect(),
                dirty_groups: (0..REGISTERS).map(|_| random.below(65) as u8).collect(),
                dirty_mask: 0,
                events: Vec::new(),
                has_window: false,
                plain_writes: 0,
            }
        }
    }

    impl IDeviceState for Engine {
        fn read(&self, offset: i32) -> i32 {
            let index = usize::try_from(offset / 4).unwrap_or(usize::MAX);
            self.registers.get(index).copied().unwrap_or(0)
        }

        fn write(&mut self, offset: i32, data: i32) {
            let index = usize::try_from(offset / 4).unwrap_or(usize::MAX);
            if index >= REGISTERS {
                self.events.push((offset, data, self.dirty_mask));
                return;
            }
            if self.shadow_enabled {
                self.shadow[index] = data;
            }
            if self.registers[index] != data {
                self.registers[index] = data;
                if self.dirty_groups[index] != 0 {
                    self.dirty_mask |= 1 << (self.dirty_groups[index] - 1);
                }
            }
            if self.plain[index] == 0 {
                self.events.push((offset, data, self.dirty_mask));
                self.dirty_mask = 0;
                self.shadow_enabled = data & 1 != 0;
            } else {
                self.plain_writes += 1;
            }
        }
    }

    impl Mme2Target for Engine {
        fn register_window(&mut self) -> Option<RegisterWindow> {
            let shadow = if self.shadow_enabled {
                self.shadow.as_mut_ptr()
            } else {
                ptr::null_mut()
            };
            // SAFETY: All of them have this many elements and are never reallocated.
            self.has_window.then(|| unsafe {
                RegisterWindow::new(
                    self.registers.as_mut_ptr(),
                    shadow,
                    self.plain.as_ptr(),
                    self.dirty_groups.as_ptr(),
                    &raw mut self.dirty_mask,
                    REGISTERS as u32,
                )
            })
        }
    }

    fn compile_mme1(code: &[i32], direct_writes: bool) -> MacroJit {
        let program = MacroCompiled::compile(code).unwrap();
        MacroJit::compile_mme1(&program, direct_writes).unwrap()
    }

    fn assert_mme1_parity<S: Mme2Target + PartialEq + Debug>(
        jit: &MacroJit,
        code: &[i32],
        (mut expected, mut state): (S, S),
        arg0: i32,
        args: &[i32],
        name: &str,
    ) -> S {
        let mut interpreter = MacroInterpreter::new();
        *interpreter.fifo_mut() = arguments(args);
        interpreter.execute(code, &mut expected, arg0);
        let mut fifo = arguments(args);
        jit.execute_mme1(&mut fifo, &mut state, arg0);

        let context = || format!("{name}: arg0={arg0:#x} args={args:x?} code={code:#010x?}");
        assert!(state == expected, "{}", context());
        assert_eq!(&fifo, interpreter.fifo_mut(), "{}", context());
        state
    }

    #[test]
    fn sample_macros_match_the_interpreter() {
        let mut compiled = HashMap::new();
        for_sample_macros(|name, code, seed, arg0, args| {
            let jit = compiled
                .entry(code.to_vec())
                .or_insert_with(|| compile_mme1(code, false));
            let states = (Recorder::new(seed), Recorder::new(seed));
            assert_mme1_parity(jit, code, states, arg0, args, name);
        });
    }

    #[test]
    fn random_macros_match_the_interpreter() {
        for_random_macros(0xFEED_5678_9ABC, fuzz_count(1000), |code, seed, args| {
            let states = (Recorder::new(seed), Recorder::new(seed));
            let jit = compile_mme1(code, false);
            assert_mme1_parity(&jit, code, states, arg0_for(seed), args, "random");
        });
    }

    #[test]
    fn direct_writes_match_the_engine() {
        let mut slow = 0;
        for_random_macros(0xD1EC_7000_0001, fuzz_count(1000), |code, seed, args| {
            let engine = Engine::new(seed);
            let mut exposed = engine.clone();
            exposed.has_window = true;
            let jit = compile_mme1(code, true);
            let states = (engine, exposed);
            let state = assert_mme1_parity(&jit, code, states, arg0_for(seed), args, "direct");
            slow += state.plain_writes;
        });
        assert_eq!(slow, 0, "plain writes that went through the engine");
    }

    #[test]
    fn code_for_direct_writes_works_without_a_window() {
        for_sample_macros(|name, code, seed, arg0, args| {
            if seed < 2 {
                let jit = compile_mme1(code, true);
                let states = (Engine::new(seed), Engine::new(seed));
                assert_mme1_parity(&jit, code, states, arg0, args, name);
            }
        });
    }

    #[test]
    fn endless_macros_are_stopped() {
        let code = [branch(false, false, R0, 0), NOP, NOP, NOP];
        let mut state = Recorder::new(0);
        compile_mme1(&code, false).execute_mme1(&mut VecDeque::new(), &mut state, 0);
        assert_eq!(state.writes, []);

        // LOOP is of no use for that, so jump by zero.
        let mut inst = idle_inst();
        inst.alu[0].op = alu_op::JAL;
        let code = encode(&[inst]);
        let (jit, _) = MacroJit::compile_mme2(&code, 0, false).unwrap();
        let mut shared = Mme2SharedState::new();
        jit.execute_mme2(&mut VecDeque::new(), &mut shared, &mut state, None, None, 0);
        assert_eq!(state.writes, []);
    }

    /// Fails on every write.
    struct Broken(usize);

    impl IDeviceState for Broken {
        fn read(&self, _offset: i32) -> i32 {
            0
        }
        fn write(&mut self, _offset: i32, data: i32) {
            self.0 += 1;
            panic!("cannot write {data}");
        }
    }

    impl Mme2Target for Broken {}

    #[test]
    fn panics_get_through() {
        let code = [
            imm_op(1, 2, R0, R0, method(0x1000, 1)),
            imm_op(1, 4, R0, 1, 0),
            exit(imm_op(1, 4, R0, 1, 1)),
            NOP,
            NOP,
        ];
        let jit = compile_mme1(&code, false);
        let mut state = Broken(0);
        let panic = catch_unwind(AssertUnwindSafe(|| {
            jit.execute_mme1(&mut VecDeque::new(), &mut state, 7);
        }))
        .unwrap_err();
        assert_eq!(
            panic.downcast_ref::<String>().map(String::as_str),
            Some("cannot write 7")
        );
        assert_eq!(state.0, 1, "nothing is written after the first panic");
    }

    // -----------------------------------------------------------------------
    // MMEv2
    // -----------------------------------------------------------------------

    pub fn idle_inst() -> Mme2Inst {
        let zero = u128::from(reg::ZERO);
        let bits =
            zero << 5 | zero << 15 | zero << 20 | zero << 25 | zero << 51 | zero << 56 | zero << 61;
        Mme2Inst::decode((bits >> 64) as u32, (bits >> 32) as u32, bits as u32)
    }

    pub fn encode(insts: &[Mme2Inst]) -> Vec<i32> {
        insts
            .iter()
            .flat_map(|inst| {
                let [alu0, alu1] = inst.alu;
                let [out0, out1] = inst.out;
                let bits = [
                    (u32::from(inst.end_next), 0),
                    (u32::from(inst.pred_mode), 1),
                    (u32::from(inst.pred), 5),
                    (u32::from(alu0.op), 10),
                    (u32::from(alu0.dst), 15),
                    (u32::from(alu0.src[0]), 20),
                    (u32::from(alu0.src[1]), 25),
                    (u32::from(inst.imm[0]), 30),
                    (u32::from(alu1.op), 46),
                    (u32::from(alu1.dst), 51),
                    (u32::from(alu1.src[0]), 56),
                    (u32::from(alu1.src[1]), 61),
                    (u32::from(inst.imm[1]), 66),
                    (u32::from(out0.mthd), 82),
                    (u32::from(out0.emit), 85),
                    (u32::from(out1.mthd), 89),
                    (u32::from(out1.emit), 92),
                ]
                .iter()
                .fold(0u128, |bits, &(field, shift)| {
                    bits | u128::from(field) << shift
                });
                let words = [bits >> 64, bits >> 32, bits].map(|word| word as u32);
                assert_eq!(&Mme2Inst::decode(words[0], words[1], words[2]), inst);
                words.map(|word| word as i32)
            })
            .collect()
    }

    /// Everything a macro can change apart from the target.
    #[derive(Debug, PartialEq)]
    struct SharedOutcome {
        dram: Vec<u32>,
        dma: [u32; 4],
        grid: Option<u64>,
        left: usize,
        memory: Vec<u8>,
    }

    /// Initial conditions of an `MMEv2` macro.
    #[derive(Debug)]
    pub struct Setup<'a> {
        pub code: &'a [i32],
        pub start: usize,
        pub dram: &'a [u32],
        pub arg0: i32,
        pub args: &'a [i32],
        /// Whether there is memory for DMA.
        pub has_memory: bool,
    }

    impl Setup<'_> {
        fn run(
            &self,
            run: impl FnOnce(&mut VecDeque<FifoWord>, &mut Mme2SharedState, Option<&MemoryManager>),
        ) -> SharedOutcome {
            let memory = self.has_memory.then(fifoed_memory);
            let mut fifo = arguments(self.args);
            let mut shared = Mme2SharedState::new();
            let [x, y, z] = [0x20, 0x21, 0x22].map(|index| shared.dram_read(index));
            shared.dram[..self.dram.len()].copy_from_slice(self.dram);
            shared.set_indirect_grid(Some(0x1234), [x, y, z]);
            shared.mem_addr_lo = FIFOED_VA as u32;
            run(&mut fifo, &mut shared, memory.as_ref());
            let mut contents = vec![0; 0x2000];
            if let Some(memory) = &memory {
                memory.read_bytes_into(FIFOED_VA, &mut contents, false);
            }
            SharedOutcome {
                dma: [
                    shared.dram_addr,
                    shared.mem_addr_hi,
                    shared.mem_addr_lo,
                    shared.dma_read_fifo_count,
                ],
                grid: shared.indirect_grid_gpu_va(),
                dram: shared.dram.to_vec(),
                left: fifo.len(),
                memory: contents,
            }
        }

        /// Runs the macro in both ways. `None` if it does not end soon.
        fn assert_parity<S: Mme2Target + PartialEq + Debug>(
            &self,
            jit: &MacroJit,
            (mut expected, mut state): (S, S),
        ) -> Option<S> {
            let mut ended = false;
            let shared = self.run(|fifo, shared, memory| {
                ended = execute_mme2_limited(
                    self.code,
                    self.start,
                    self.arg0,
                    fifo,
                    shared,
                    &mut expected,
                    memory,
                    None,
                    5_000,
                );
            });
            if !ended {
                return None;
            }
            let jit_shared = self.run(|fifo, shared, memory| {
                jit.execute_mme2(fifo, shared, &mut state, memory, None, self.arg0);
            });
            assert_eq!(state, expected, "{self:#x?}");
            assert_eq!(jit_shared, shared, "{self:#x?}");
            Some(state)
        }
    }

    /// Checks a macro against the interpreter with the given and some other arguments.
    pub fn assert_mme2_parity(name: &str, setup: &Setup<'_>) {
        let (jit, words) = MacroJit::compile_mme2(setup.code, setup.start, false)
            .unwrap_or_else(|error| panic!("{name}: {error}"));
        assert!(words.end <= setup.code.len());
        let states = (Recorder::new(1), Recorder::new(1));
        assert!(setup.assert_parity(&jit, states).is_some(), "{name}");

        let mut random = Random(0x5107);
        let mut dram = setup.dram.to_vec();
        for seed in 0..16 {
            for word in &mut dram {
                if random.below(4) == 0 {
                    *word = random.value() as u32;
                }
            }
            let args: Vec<i32> = (0..random.below(40))
                .map(|index| match setup.args.get(index as usize) {
                    Some(&arg) if random.below(3) != 0 => arg,
                    _ => random.value(),
                })
                .collect();
            let arg0 = if random.below(2) == 0 {
                setup.arg0
            } else {
                random.below(0x40) as i32
            };
            let setup = Setup {
                dram: &dram,
                arg0,
                args: &args,
                ..*setup
            };
            setup.assert_parity(&jit, (Recorder::new(seed), Recorder::new(seed)));
        }
    }

    fn random_inst(random: &mut Random, index: usize, len: usize) -> Mme2Inst {
        let mut inst = idle_inst();
        inst.end_next = random.below(12) == 0;
        if random.below(3) == 0 {
            inst.pred_mode = random.below(16) as u8;
            inst.pred = random_source(random);
        }
        let mut has_control = false;
        for lane in 0..2 {
            // Methods, small numbers or anything.
            inst.imm[lane] = match random.below(6) {
                0 => (0x2380 / 4) | (1 << 12),
                1 => (0x550 / 4 + random.below(10)) as u16,
                2 | 3 => random.below(8) as u16,
                _ => random.next() as u16,
            };
            let alu = &mut inst.alu[lane];
            if random.below(5) == 0 {
                continue;
            }
            alu.op = random.below(32) as u8;
            alu.dst = match random.below(6) {
                0 => reg::ZERO,
                1 => 20 + random.below(4) as u8,
                _ => random.below(5) as u8,
            };
            alu.src = [random_source(random), random_source(random)];
            if !(alu_op::LOOP..=alu_op::BEQ).contains(&alu.op) {
                continue;
            }
            if has_control && random.below(16) != 0 {
                alu.op = alu_op::OR;
                continue;
            }
            has_control = true;
            let left = (len - index) as u32;
            inst.imm[lane] = match alu.op {
                alu_op::LOOP => {
                    if random.below(4) != 0 {
                        // Loop count in the other immediate.
                        alu.src[0] = reg::IMMPAIR;
                    }
                    random.below(left + 1) as u16
                }
                alu_op::JAL => (random.below(left + 1) + u32::from(random.below(8) != 0)) as u16,
                // Any flags in the bits between, and sometimes backwards.
                _ => match random.below(8) {
                    0 => 0x1000,
                    1 => 0x1FFE,
                    _ => random.below(left + 1) as u16,
                },
            };
            if alu.op >= alu_op::BLT {
                inst.imm[lane] |= (random.below(8) << 13) as u16;
            }
        }
        for out in &mut inst.out {
            if random.below(2) == 0 {
                out.mthd = random.below(8) as u8;
            }
            if random.below(2) == 0 {
                out.emit = random.below(16) as u8;
            }
        }
        inst
    }

    fn random_source(random: &mut Random) -> u8 {
        match random.below(16) {
            0 => reg::ZERO,
            1..=3 => reg::IMM,
            4 => reg::IMMPAIR,
            5 => reg::IMM32,
            6 | 7 => reg::LOAD0,
            8 => reg::LOAD1,
            9 => 20 + random.below(12) as u8,
            _ => random.below(5) as u8,
        }
    }

    /// Runs random programs until `count` of them passed `check`, which returns false for
    /// those that do not end.
    fn for_random_vliw(
        seed: u64,
        count: usize,
        direct_writes: bool,
        mut check: impl FnMut(&MacroJit, u32, &Setup<'_>) -> bool,
    ) {
        let mut random = Random(seed);
        let (mut checked, mut unsupported) = (0, 0);
        while checked < count {
            let len = 1 + random.below(12) as usize;
            let mut insts: Vec<Mme2Inst> = (0..len)
                .map(|index| random_inst(&mut random, index, len))
                .collect();
            if random.below(4) != 0 {
                let mut end = idle_inst();
                end.end_next = true;
                insts.extend([end, idle_inst()]);
            }
            let start = random.below(2) as usize;
            let mut code = encode(&vec![idle_inst(); start]);
            code.extend(encode(&insts));
            let (jit, words) = match MacroJit::compile_mme2(&code, start, direct_writes) {
                Ok(compiled) => compiled,
                Err(MmeJitError::Macro(_)) => {
                    unsupported += 1;
                    continue;
                }
                Err(error) => panic!("{error}: {insts:#x?}"),
            };
            assert!(words.start <= start * 3 && words.end <= code.len());

            for _ in 0..4 {
                let dram: Vec<u32> = (0..0x40).map(|_| random.value() as u32).collect();
                let args: Vec<i32> = (0..random.below(12)).map(|_| random.value()).collect();
                let setup = Setup {
                    code: &code,
                    start,
                    dram: &dram,
                    arg0: random.value(),
                    args: &args,
                    has_memory: false,
                };
                checked += usize::from(check(&jit, random.next(), &setup));
            }
        }
        assert!(unsupported < count / 10, "{unsupported} not supported");
    }

    #[test]
    fn random_vliw_macros_match_the_interpreter() {
        for_random_vliw(
            0x7100_0000_0001,
            fuzz_count(6000),
            false,
            |jit, seed, setup| {
                let states = (Recorder::new(seed), Recorder::new(seed));
                setup.assert_parity(jit, states).is_some()
            },
        );
    }

    #[test]
    fn direct_vliw_writes_match_the_engine() {
        let mut slow = 0;
        for_random_vliw(
            0x7100_0000_0002,
            fuzz_count(4000),
            true,
            |jit, seed, setup| {
                let engine = Engine::new(seed);
                let mut exposed = engine.clone();
                exposed.has_window = true;
                let state = setup.assert_parity(jit, (engine, exposed));
                slow += state.as_ref().map_or(0, |state| state.plain_writes);
                state.is_some()
            },
        );
        assert_eq!(slow, 0, "plain writes that went through the engine");
    }

    #[test]
    fn dma_matches_the_interpreter() {
        const ADDRESS: u16 = 0x554 / 4;
        const DRAM_ADDRESS: u16 = 0x558 / 4;
        /// Register holding `FIFOED_VA`.
        const BASE: u8 = 22;
        const COUNTED: [u16; 4] = [0x55C / 4, 0x560 / 4, 0x564 / 4, 0x570 / 4];

        let mut random = Random(0xD3A);
        for seed in 0..300 {
            let mut insts: Vec<Mme2Inst> = (0..2 + random.below(14))
                .map(|_| {
                    let mut inst = idle_inst();
                    if random.below(4) == 0 {
                        inst.pred_mode = random.below(16) as u8;
                        inst.pred = random_source(&mut random);
                    }
                    inst.out[0].mthd = out_op::IMM0;
                    inst.out[0].emit = out_op::IMM1;
                    let (method, data) = match random.below(10) {
                        0 => (DRAM_ADDRESS, random.below(0x40)),
                        // Aligned, within the first page or across its end.
                        1 => (ADDRESS, FIFOED_VA as u32 + random.below(0x480) * 4),
                        2..=4 => (COUNTED[random.below(4) as usize], random.below(6)),
                        5 | 6 => {
                            let lane = random.below(2) as usize;
                            inst.alu[lane].op = alu_op::EXTENDED;
                            (0x100, 0)
                        }
                        _ => {
                            inst.out[0].emit = out_op::LOAD0;
                            inst.out[1].emit = out_op::LOAD1;
                            (0x200 | 1 << 12, 0)
                        }
                    };
                    inst.imm = [method, data as u16];
                    if method == ADDRESS {
                        // Too large for an immediate.
                        inst.alu[0].op = alu_op::OR;
                        inst.alu[0].src = [reg::IMMPAIR, BASE];
                        inst.out[0].emit = out_op::ALU0;
                    }
                    inst
                })
                .collect();
            let mut first = idle_inst();
            first.alu[0].op = alu_op::SLL;
            first.alu[0].dst = BASE;
            first.alu[0].src = [reg::IMM, reg::IMMPAIR];
            first.imm = [1, FIFOED_VA.trailing_zeros() as u16];
            insts.insert(0, first);
            let code = encode(&insts);
            let args: Vec<i32> = (0..random.below(12)).map(|_| random.value()).collect();
            let dram: Vec<u32> = (0..0x60).map(|_| random.next()).collect();
            let setup = Setup {
                code: &code,
                start: 0,
                dram: &dram,
                arg0: random.value(),
                args: &args,
                has_memory: true,
            };
            let (jit, _) = MacroJit::compile_mme2(&code, 0, false).unwrap();
            let states = (Recorder::new(seed), Recorder::new(seed));
            assert!(setup.assert_parity(&jit, states).is_some());
        }
    }

    #[test]
    fn writing_the_dispatch_grid_forgets_its_buffer() {
        for index in [
            0x1F,
            0x20,
            0x21,
            0x22,
            0x23,
            MME2_DRAM_COUNT as u16 - 1,
            0xC00,
            0xFFFF,
        ] {
            let mut write = idle_inst();
            write.alu[0].op = alu_op::DWRITE;
            write.alu[0].src = [reg::IMM, reg::LOAD0];
            write.imm[0] = index;
            write.end_next = true;
            let code = encode(&[write, idle_inst()]);
            let setup = Setup {
                code: &code,
                start: 0,
                dram: &[],
                arg0: 0x1234,
                args: &[],
                has_memory: false,
            };
            let (jit, _) = MacroJit::compile_mme2(&code, 0, false).unwrap();
            let states = (Recorder::new(0), Recorder::new(0));
            assert!(setup.assert_parity(&jit, states).is_some());
        }
    }

    #[test]
    fn two_control_operations_are_not_supported() {
        let mut inst = idle_inst();
        inst.alu[0].op = alu_op::JAL;
        inst.alu[1].op = alu_op::LOOP;
        let result = MacroJit::compile_mme2(&encode(&[inst]), 0, false);
        assert!(matches!(result, Err(MmeJitError::Macro(_))));
        let result = MacroJit::compile_mme2(&[0; 3], 1, false);
        assert!(matches!(result, Err(MmeJitError::Macro(_))));
    }
}
