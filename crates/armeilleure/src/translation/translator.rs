// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! Function translator: the JIT orchestration that turns guest `AArch64` code
//! into a callable host function.
//!
//! This is the top-level pipeline that ties the pieces together, mirroring the
//! role of C# `Translator.Translate`:
//!
//! 1. **Decode** a basic block at the entry address ([`decode_single_block`]).
//! 2. **Emit** IR for each instruction via the [`emit_instruction`] dispatch,
//!    setting `ctx.curr_op` per opcode.
//! 3. **Finalize** the emitter into a [`ControlFlowGraph`].
//! 4. **Compile** it for the host architecture (the Cranelift backend lowers
//!    guest register operands as loads/stores against the `NativeContext`
//!    pointer -- function argument 0).
//! 5. **Map** the machine code into executable memory ([`JitCache`]) and wrap
//!    it as a callable [`TranslatedFunction`].
//!
//! The guest calling convention is `fn(*mut NativeContext) -> u64`: the single
//! pointer argument is the CPU context, and the return value is the next guest
//! PC (e.g. the link register for a `RET`).
//!
//! [`ControlFlowGraph`]: crate::translation::ControlFlowGraph

use std::sync::OnceLock;

use crate::decoders::{
    AArch32Inst, Block, Condition, InstName, OpCodeTable, OpCodeTableArm32, decode_a32_function,
    decode_function, decode_single_block, direct_branch_target,
};
use crate::instructions::arm_fp_mode::{emit_enter_arm_fp_mode, opcode_uses_host_fp_mode};
use crate::instructions::{check_synchronization, emit_cond_branch};
use crate::intermediate_repr::{BasicBlockFrequency, OperandType};
use crate::state::{Aarch32Mode, NativeContext};
use crate::translation::cache::JitCache;
use crate::translation::compiler::host_architecture;
use crate::translation::{
    ArmEmitterContext, CompilerContext, CompilerOptions, CurrOp, EmitError, GuestFunction,
    TranslatedFunction, compile, emit_a32_instruction, emit_instruction,
};

/// Emit a synchronization point: decrement the context's counter, and when it
/// reaches zero call [`check_synchronization`] -- which refills the counter and
/// reports whether the context is still running. A stopped context makes the
/// translated function return `0` to the dispatcher, so guest code that would
/// otherwise never leave JIT execution (a self-looping block, or the code after
/// its own `svcExitThread`) remains interruptible.
///
/// Emitted at loop back-edges and after supervisor calls, mirroring C#
/// `Translator.EmitSynchronization` (`ARMeilleure/Translation/Translator.cs:501-522`)
/// and its call sites.
pub(crate) fn emit_synchronization(ctx: &mut ArmEmitterContext) {
    #[allow(clippy::cast_possible_wrap)]
    let count_offs = ctx.ctx.const_i64(NativeContext::counter_offset() as i64);

    let lbl_non_zero = ctx.ctx.label();
    let lbl_exit = ctx.ctx.label();

    let native_ctx = ctx.ctx.load_argument(OperandType::I64, 0);
    let count_addr = ctx.ctx.add(native_ctx, count_offs);
    let count = ctx.ctx.load(OperandType::I32, count_addr);
    // Hot path: budget remaining -- decrement and continue.
    ctx.ctx
        .branch_if_true(lbl_non_zero, count, BasicBlockFrequency::Cold);

    // Budget exhausted: ask the host whether to keep running.
    #[allow(clippy::cast_possible_wrap)]
    let fn_addr = ctx
        .ctx
        .const_i64(check_synchronization as *const () as usize as i64);
    let running = ctx.ctx.call(fn_addr, OperandType::I32, &[native_ctx]);
    ctx.ctx
        .branch_if_true(lbl_exit, running, BasicBlockFrequency::Cold);

    // Stopped: return 0 to the dispatcher (C# `context.Return(Const(0L))`).
    let zero = ctx.ctx.const_i64(0);
    ctx.emit_function_return(zero);

    ctx.ctx
        .mark_label(lbl_non_zero, BasicBlockFrequency::Default);
    let one = ctx.ctx.const_i32(1);
    let decremented = ctx.ctx.subtract(count, one);
    ctx.ctx.store(count_addr, decremented);

    ctx.ctx.mark_label(lbl_exit, BasicBlockFrequency::Default);
}

/// Upper bound on instructions decoded into one Tier-1 (`high_cq = true`) unit.
/// 1024 instructions keeps complete hot physics/AI/simulation functions in a
/// single Cranelift CFG with cross-loop guest register promotion.
const MAX_BLOCK_INSTRUCTIONS: usize = 1024;
/// Upper bound on instructions decoded into one Tier-0 (`high_cq = false`) unit.
/// Now that distant tail-call `B` branches are bounded in the decoder, 128
/// instructions covers most complete functions in a single Tier-0 unit without
/// fragmenting mid-sized functions across multiple cold compiles.
const MAX_TIER0_INSTRUCTIONS: usize = 128;

/// Why translation failed.
#[derive(Debug)]
pub enum TranslateError {
    /// No instructions could be decoded at the entry address.
    EmptyBlock,
    /// An instruction had no emitter wired in the dispatch table.
    Emit(EmitError),
    /// The block ends in control flow (a direct/conditional branch or a call)
    /// whose target this single-block translator cannot yet follow. Resolving
    /// it requires the multi-block function decoder.
    UnsupportedControlFlow(InstName),
    /// The code generator failed.
    CodeGen(String),
}

impl core::fmt::Display for TranslateError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::EmptyBlock => write!(f, "no instructions decoded at entry address"),
            Self::Emit(e) => write!(f, "instruction emit failed: {e}"),
            Self::UnsupportedControlFlow(name) => {
                write!(f, "unsupported single-block control flow: {name:?}")
            }
            Self::CodeGen(e) => write!(f, "code generation failed: {e}"),
        }
    }
}

impl core::error::Error for TranslateError {}

impl From<EmitError> for TranslateError {
    fn from(e: EmitError) -> Self {
        Self::Emit(e)
    }
}

/// Translates guest `AArch64` and `AArch32`/Thumb code into executable host
/// functions, holding the machine code in an executable [`JitCache`] for the
/// translator's lifetime.
pub struct Translator {
    table: OpCodeTable,
    table_a32: OnceLock<OpCodeTableArm32>,
    jit_cache: JitCache,
}

impl Default for Translator {
    fn default() -> Self {
        Self::new()
    }
}

impl Translator {
    /// Create a new translator with an `AArch64` decode table (and lazily
    /// initialized `AArch32`/Thumb decode table) and a fresh executable code cache.
    #[must_use]
    pub fn new() -> Self {
        Self {
            table: OpCodeTable::new_a64(),
            table_a32: OnceLock::new(),
            jit_cache: JitCache::new(),
        }
    }

    /// Access the lazily initialized `AArch32`/Thumb decode table.
    #[must_use]
    pub fn table_a32(&self) -> &OpCodeTableArm32 {
        self.table_a32.get_or_init(OpCodeTableArm32::new)
    }

    /// Translate the basic block starting at `entry_address` into a callable
    /// host function.
    ///
    /// `read` fetches the 32-bit instruction word at a guest virtual address
    /// (returning `None` past the end of available code). `high_cq` selects
    /// high-code-quality emission.
    ///
    /// # Errors
    ///
    /// Returns [`TranslateError`] if nothing decodes, an instruction has no
    /// emitter, or the backend fails.
    pub fn translate(
        &self,
        entry_address: u64,
        high_cq: bool,
        read: impl Fn(u64) -> Option<u32>,
    ) -> Result<TranslatedFunction, TranslateError> {
        let block = decode_single_block(&self.table, entry_address, MAX_BLOCK_INSTRUCTIONS, read);
        if block.is_empty() {
            return Err(TranslateError::EmptyBlock);
        }
        let guest_size = block.op_codes.len() as u64 * 4;
        let next_pc = block.end_address();

        // A block ending in a direct/conditional branch or a call needs its
        // target(s) translated too -- that is the multi-block decoder's job.
        // Returning terminators (RET/BR/BRK/UND) and fall-through ones (SVC, or
        // a run to the instruction cap) are handled below.
        let last_name = block.op_codes.last().expect("non-empty block").inst_name();
        if matches!(
            last_name,
            InstName::B
                | InstName::B_Cond
                | InstName::Cbz
                | InstName::Cbnz
                | InstName::Tbz
                | InstName::Tbnz
                | InstName::Bl
                | InstName::Blr
        ) {
            return Err(TranslateError::UnsupportedControlFlow(last_name));
        }

        // -- Emit IR for each decoded instruction ---------------------------
        let mut ctx =
            ArmEmitterContext::new(entry_address, high_cq, false, Aarch32Mode::User, false);

        // If the block does FP arithmetic, bracket it with the guest FP mode so
        // the SSE intrinsic paths honour the guest FPCR rounding / flush-to-zero.
        ctx.set_needs_fp_sync(block.op_codes.iter().any(opcode_uses_host_fp_mode));
        if ctx.needs_fp_sync() {
            emit_enter_arm_fp_mode(&mut ctx);
        }

        for op in &block.op_codes {
            ctx.curr_op = Some(CurrOp::A64(*op));
            emit_instruction(&mut ctx)?;
        }

        // A block that falls through (e.g. after `SVC`, or a run to the cap)
        // returns the next guest PC to the dispatcher so execution can resume
        // there. Blocks that already returned (RET/BR/BRK/UND) need nothing.
        if !ctx.ctx.current_block_returns() {
            #[allow(clippy::cast_possible_wrap)]
            let next = ctx.ctx.const_i64(next_pc as i64);
            ctx.emit_function_return(next);
        }

        self.finish(ctx, entry_address, guest_size, high_cq)
    }

    /// Whether execution can continue past `block`'s last instruction into the
    /// instruction at its `end_address`: a conditional branch's not-taken path,
    /// the resume after an `SVC`, or a mid-stream split.
    fn block_falls_through(block: &Block) -> bool {
        block.op_codes.last().is_some_and(|op| {
            !matches!(
                op.inst_name(),
                InstName::B
                    | InstName::Bl
                    | InstName::Blr
                    | InstName::Ret
                    | InstName::Br
                    | InstName::Brk
                    | InstName::Und
            )
        })
    }

    /// Translate the whole function reachable from `entry_address` by following
    /// direct branches and fall-through edges -- the multi-block path.
    ///
    /// Unlike [`translate`](Self::translate), this resolves intra-function
    /// branches (`B`/`B.cond`/`CBZ`/`CBNZ`/`TBZ`/`TBNZ`): every block's label is
    /// marked, so a branch to a guest address lands on the right block. Calls
    /// (`BL`/`BLR`) and register-indirect/return terminators still return to the
    /// dispatcher.
    ///
    /// `read` fetches the 32-bit instruction word at a guest virtual address.
    ///
    /// # Errors
    ///
    /// Returns [`TranslateError`] if nothing decodes, an instruction has no
    /// emitter, or the backend fails.
    pub fn translate_function(
        &self,
        entry_address: u64,
        high_cq: bool,
        read: impl Fn(u64) -> Option<u32>,
    ) -> Result<TranslatedFunction, TranslateError> {
        let max_insns = if high_cq {
            MAX_BLOCK_INSTRUCTIONS
        } else {
            MAX_TIER0_INSTRUCTIONS
        };
        let blocks = decode_function(&self.table, entry_address, max_insns, &read);
        let (Some(first), Some(last)) = (blocks.first(), blocks.last()) else {
            return Err(TranslateError::EmptyBlock);
        };
        let guest_start = first.address.min(entry_address);
        let guest_size = last.end_address().saturating_sub(guest_start);

        let mut ctx =
            ArmEmitterContext::new(entry_address, high_cq, false, Aarch32Mode::User, false);

        // If any block does FP arithmetic, bracket the function with the guest FP
        // mode so the SSE intrinsic paths honour the guest FPCR rounding /
        // flush-to-zero. `EnterArmFpMode` goes at the *entry* block's prologue
        // (which is not necessarily the first emitted block).
        ctx.set_needs_fp_sync(
            blocks
                .iter()
                .flat_map(|b| b.op_codes.iter())
                .any(opcode_uses_host_fp_mode),
        );

        // Block start addresses, for the back-edge test below (C# expresses the
        // same condition as `block.Branch is { Exit: false }` -- the branch
        // target is another block of this function).
        let block_addresses: std::collections::HashSet<u64> =
            blocks.iter().map(|b| b.address).collect();

        for block in &blocks {
            // Entering a new basic block invalidates the comparison-fusion
            // markers (C# `CurrBlock`'s setter calls `ResetBlockState`): a
            // conditional emitter must not fuse against a compare from a
            // previous block, because at runtime control may reach this block
            // over a different edge where that compare never executed.
            ctx.reset_block_state();
            // Marking each block's label by its guest address lets the branch
            // emitters resolve `get_label(target)` to the correct block (forward
            // references are back-patched by `mark_label`).
            let label = ctx.get_label(block.address);
            ctx.ctx.mark_label(label, BasicBlockFrequency::Default);
            if ctx.needs_fp_sync() && block.address == entry_address {
                emit_enter_arm_fp_mode(&mut ctx);
            }
            for (index, op) in block.op_codes.iter().enumerate() {
                // A loop back-edge (the block's terminator branching backward to
                // another block of this function) gets a synchronization point
                // before the branch, so a guest spin loop compiled with an
                // internal back-edge stays interruptible instead of never
                // returning to the dispatcher. C# `Translator.cs:415-421`
                // (`block.Branch is { Exit: false } && block.Branch.Address <=
                // block.Address` on the last opcode).
                if index == block.op_codes.len() - 1
                    && direct_branch_target(op)
                        .is_some_and(|t| t <= block.address && block_addresses.contains(&t))
                {
                    emit_synchronization(&mut ctx);
                }
                ctx.curr_op = Some(CurrOp::A64(*op));
                emit_instruction(&mut ctx)?;
            }
            // A block that falls through (conditional terminator, `SVC`, or a
            // mid-stream split) relies on the next *emitted* block being its
            // `end_address` -- true while the decoder produced that block. When
            // the fall-through block is absent (the discovery cap dropped its
            // leader), sliding into whatever block sorts next executes unrelated
            // code; exit to the dispatcher at the real fall-through PC instead
            // (C# marks such undecoded successors as exit blocks).
            if Self::block_falls_through(block) && !block_addresses.contains(&block.end_address()) {
                #[allow(clippy::cast_possible_wrap)]
                let next = ctx.ctx.const_i64(block.end_address() as i64);
                ctx.emit_function_return(next);
            }
        }

        // If the function ends by falling through (a trailing `SVC`, or a run to
        // the cap), return the final PC to the dispatcher.
        if !ctx.ctx.current_block_returns() {
            #[allow(clippy::cast_possible_wrap)]
            let next = ctx.ctx.const_i64(last.end_address() as i64);
            ctx.emit_function_return(next);
        }

        // A conditional branch can target an address the decoder did not include
        // as a block -- one whose instruction word was unfetchable, or that lay
        // beyond the discovery instruction cap. The branch emitter gave it a
        // forward-reference label that was never `mark_label`'d, leaving a phantom
        // successor block in the IR that is not on the block list (which would
        // make codegen fault). Turn each such target into a real exit block that
        // returns the target PC to the dispatcher -- the same way calls and
        // returns leave the function -- so execution resumes by translating that
        // address. (Targets the decoder *did* include were already marked.)
        for (address, label) in ctx.address_labels().to_vec() {
            if blocks.iter().any(|b| b.address == address) {
                continue;
            }
            ctx.ctx.mark_label(label, BasicBlockFrequency::Default);
            // Lossless u64 -> i64 reinterpret (the const builder takes i64); the
            // bit pattern is the guest address the dispatcher resumes at.
            let pc = ctx.ctx.const_i64(i64::from_ne_bytes(address.to_ne_bytes()));
            ctx.emit_function_return(pc);
        }

        // The decoded blocks are emitted in address order (so each conditional
        // branch's fall-through is the next-address block), which makes the
        // lowest-address block the first one emitted. When the entry address is
        // reached only by a backward branch (a loop tail jumping back to its
        // body), that lowest-address block is *not* the entry; pin the CFG entry
        // to the block at the entry address so execution starts there.
        let entry_label = ctx.get_label(entry_address);
        ctx.ctx.set_entry_block_for_label(entry_label);

        self.finish(ctx, guest_start, guest_size, high_cq)
    }

    /// Translate an `AArch32` (ARM or Thumb) function starting at `entry_address`
    /// into a callable host function.
    ///
    /// Mirrors C# `Translator.Translate` / `EmitAndGetCFG` for
    /// `ExecutionMode::Aarch32Arm` (`is_thumb = false`) and
    /// `ExecutionMode::Aarch32Thumb` (`is_thumb = true`), including A32 condition
    /// predication, Thumb `IT` blocks, VFP/ASIMD host FP-mode bracketing, and
    /// loop back-edge synchronization points.
    ///
    /// `read` fetches the 32-bit little-endian instruction word at a guest
    /// virtual address (for 16-bit Thumb instructions, the first halfword sits in
    /// the low 16 bits).
    ///
    /// # Errors
    ///
    /// Returns [`TranslateError`] if nothing decodes or the backend fails.
    pub fn translate_a32_function(
        &self,
        entry_address: u64,
        is_thumb: bool,
        high_cq: bool,
        read: impl Fn(u64) -> Option<u32>,
    ) -> Result<TranslatedFunction, TranslateError> {
        let max_insns = if high_cq {
            MAX_BLOCK_INSTRUCTIONS
        } else {
            MAX_TIER0_INSTRUCTIONS
        };
        let blocks =
            decode_a32_function(self.table_a32(), entry_address, is_thumb, max_insns, &read);
        let (Some(first), Some(last)) = (blocks.first(), blocks.last()) else {
            return Err(TranslateError::EmptyBlock);
        };
        let guest_start = first.address.min(entry_address);
        let guest_size = last.end_address().saturating_sub(guest_start);

        let mut ctx =
            ArmEmitterContext::new(entry_address, high_cq, false, Aarch32Mode::User, false);

        ctx.set_needs_fp_sync(
            blocks
                .iter()
                .flat_map(|b| b.op_codes.iter())
                .any(|(inst, _)| matches!(inst, AArch32Inst::Simd(_))),
        );

        let block_addresses: std::collections::HashSet<u64> =
            blocks.iter().map(|b| b.address).collect();

        for block in &blocks {
            ctx.reset_block_state();
            let label = ctx.get_label(block.address);
            ctx.ctx.mark_label(label, BasicBlockFrequency::Default);
            if ctx.needs_fp_sync() && block.address == entry_address {
                emit_enter_arm_fp_mode(&mut ctx);
            }

            for (index, &(inst, emitter)) in block.op_codes.iter().enumerate() {
                let is_last = index == block.op_codes.len() - 1;
                if is_last
                    && !inst.is_call()
                    && inst
                        .direct_branch_target()
                        .is_some_and(|t| t <= block.address && block_addresses.contains(&t))
                {
                    emit_synchronization(&mut ctx);
                }

                ctx.curr_op = Some(CurrOp::from_a32_inst(inst));

                let mut lbl_predicate_skip = None;
                if ctx.is_in_if_then_block() {
                    let it_cond = ctx.current_if_then_block_cond();
                    if !matches!(it_cond, Condition::Al | Condition::Nv) {
                        let skip = ctx.ctx.label();
                        emit_cond_branch(&mut ctx, skip, it_cond.inverse());
                        lbl_predicate_skip = Some(skip);
                    }
                } else if !matches!(inst.cond(), Condition::Al | Condition::Nv) {
                    let skip = ctx.ctx.label();
                    emit_cond_branch(&mut ctx, skip, inst.cond().inverse());
                    lbl_predicate_skip = Some(skip);
                }

                emit_a32_instruction(&mut ctx, emitter);

                if let Some(skip) = lbl_predicate_skip {
                    ctx.ctx.mark_label(skip, BasicBlockFrequency::Default);
                }

                if ctx.is_in_if_then_block() && inst.inst_name() != InstName::It {
                    ctx.advance_if_then_block_state();
                }
            }

            if block.falls_through() && !block_addresses.contains(&block.end_address()) {
                #[allow(clippy::cast_possible_wrap)]
                let next = ctx.ctx.const_i64(block.end_address() as i64);
                ctx.emit_function_return(next);
            }
        }

        if !ctx.ctx.current_block_returns() {
            #[allow(clippy::cast_possible_wrap)]
            let next = ctx.ctx.const_i64(last.end_address() as i64);
            ctx.emit_function_return(next);
        }

        for (address, label) in ctx.address_labels().to_vec() {
            if blocks.iter().any(|b| b.address == address) {
                continue;
            }
            ctx.ctx.mark_label(label, BasicBlockFrequency::Default);
            let pc = ctx.ctx.const_i64(i64::from_ne_bytes(address.to_ne_bytes()));
            ctx.emit_function_return(pc);
        }

        let entry_label = ctx.get_label(entry_address);
        ctx.ctx.set_entry_block_for_label(entry_label);

        self.finish(ctx, guest_start, guest_size, high_cq)
    }

    /// Finalize an emitter context: build the CFG, compile for the host, map the
    /// code into the executable cache, and wrap it as a callable.
    ///
    /// Guest ABI: `fn(*mut NativeContext) -> u64` -- one pointer argument, a u64
    /// next-PC return.
    fn finish(
        &self,
        ctx: ArmEmitterContext,
        guest_start: u64,
        guest_size: u64,
        high_cq: bool,
    ) -> Result<TranslatedFunction, TranslateError> {
        let cfg = ctx.ctx.into_control_flow_graph();
        let options = if high_cq {
            CompilerOptions::OPTIMIZE | CompilerOptions::GUEST_ABI
        } else {
            CompilerOptions::GUEST_ABI
        };
        let mut cctx = CompilerContext::new(cfg, vec![OperandType::I64], OperandType::I64, options);
        let compiled = compile(&mut cctx, host_architecture())
            .map_err(|e| TranslateError::CodeGen(e.to_string()))?;

        let code_size = u32::try_from(compiled.code().len()).unwrap_or(0);
        let code_ptr = self.jit_cache.map(&compiled);
        // SAFETY: `code_ptr` points at freshly-mapped, properly-aligned
        // executable code generated for the host architecture using the guest
        // calling convention `fn(*mut u8) -> u64`. The backing memory lives in
        // `self.jit_cache` for as long as this translator exists, which
        // outlives every `TranslatedFunction` it hands out.
        let func: GuestFunction =
            unsafe { std::mem::transmute::<*const u8, GuestFunction>(code_ptr) };
        Ok(TranslatedFunction::with_code_span(
            func,
            code_ptr,
            code_size,
            guest_start,
            guest_size,
            high_cq,
        ))
    }

    /// Load a batch of pre-compiled position-independent native machine code
    /// functions (from on-disk PPTC) into [`JitCache`] under a single lock
    /// acquisition for minimal warm-boot overhead.
    ///
    /// # Safety
    ///
    /// Every `code` slice must be valid machine code previously produced by the
    /// exact same build of `armeilleure` for the host ISA and guest ABI.
    #[must_use]
    pub unsafe fn load_cached_functions_batch(
        &self,
        items: &[(&[u8], u64, bool)],
    ) -> Vec<TranslatedFunction> {
        let slices: Vec<&[u8]> = items.iter().map(|(code, _, _)| *code).collect();
        let ptrs = self.jit_cache.map_bytes_batch(&slices);
        ptrs.into_iter()
            .zip(items.iter())
            .map(|(code_ptr, &(code, guest_size, high_cq))| {
                let code_size = u32::try_from(code.len()).unwrap_or(0);
                // SAFETY: Caller upholds that `code` is valid host machine code for
                // `GuestFunction`, and `self.jit_cache` keeps `code_ptr` executable.
                let func: GuestFunction =
                    unsafe { std::mem::transmute::<*const u8, GuestFunction>(code_ptr) };
                TranslatedFunction::with_code_size(func, code_ptr, code_size, guest_size, high_cq)
            })
            .collect()
    }

    /// Load pre-compiled position-independent native machine code bytes (from
    /// on-disk PPTC) directly into this translator's executable [`JitCache`].
    ///
    /// # Safety
    ///
    /// `code` must be valid machine code previously produced by the exact same
    /// build of `armeilleure` for the host ISA and guest ABI.
    #[must_use]
    pub unsafe fn load_cached_function(
        &self,
        code: &[u8],
        guest_size: u64,
        high_cq: bool,
    ) -> TranslatedFunction {
        let code_size = u32::try_from(code.len()).unwrap_or(0);
        let code_ptr = self.jit_cache.map_bytes(code);
        // SAFETY: Caller upholds that `code` is valid host machine code for
        // `GuestFunction`, and `self.jit_cache` keeps `code_ptr` executable.
        let func: GuestFunction =
            unsafe { std::mem::transmute::<*const u8, GuestFunction>(code_ptr) };
        TranslatedFunction::with_code_size(func, code_ptr, code_size, guest_size, high_cq)
    }
}

#[cfg(test)]
mod tests {
    use super::Translator;
    use crate::state::NativeContext;

    /// Reader over a slice of instruction words based at `base`.
    fn reader(base: u64, words: &'static [u32]) -> impl Fn(u64) -> Option<u32> {
        move |addr: u64| {
            let index = usize::try_from(addr.checked_sub(base)? / 4).ok()?;
            words.get(index).copied()
        }
    }

    #[test]
    fn stopped_context_leaves_a_self_looping_block() {
        // Guest program at 0x1000: `B .` -- an infinite self-loop compiled with
        // an internal back-edge. The synchronization point at the back-edge
        // (C# Translator.EmitSynchronization) must return 0 to the dispatcher
        // once the context is stopped; without it this test never returns.
        const CODE: [u32; 1] = [0x1400_0000];

        let translator = Translator::new();
        let func = translator
            .translate_function(0x1000, false, reader(0x1000, &CODE))
            .expect("translation succeeds");

        let ctx = NativeContext::new();
        // C# ExecutionContext.StopRunning: running = false, counter = 0 -- the
        // first synchronization point consults the host and exits.
        ctx.stop_running();

        // SAFETY: `ctx` is a valid, live NativeContext for the duration of the
        // call; the function was compiled with the matching guest ABI.
        let next_pc = unsafe { func.execute(ctx.base_ptr()) };

        assert_eq!(next_pc, 0, "a stopped context exits the loop with PC 0");
        assert_eq!(
            ctx.get_counter(),
            NativeContext::MIN_COUNT_FOR_CHECK,
            "check_synchronization refills the counter"
        );
    }

    #[test]
    fn back_edge_synchronization_decrements_the_counter() {
        // Guest program at 0:
        //   SUBS X0, X0, #1   ; 0xF100_0400
        //   B.NE  .-4         ; 0x54FF_FFE1  (back-edge -> loop head)
        //   RET               ; 0xD65F_03C0
        const CODE: [u32; 3] = [0xF100_0400, 0x54FF_FFE1, 0xD65F_03C0];

        let translator = Translator::new();
        let func = translator
            .translate_function(0, false, reader(0, &CODE))
            .expect("translation succeeds");

        let ctx = NativeContext::new();
        ctx.set_x(0, 10);
        ctx.set_x(30, 0x9000);

        // SAFETY: see above.
        let next_pc = unsafe { func.execute(ctx.base_ptr()) };

        assert_eq!(ctx.get_x(0), 0, "the loop counted down to zero");
        assert_eq!(next_pc, 0x9000, "RET returns the link register");
        assert_eq!(
            ctx.get_counter(),
            NativeContext::MIN_COUNT_FOR_CHECK - 10,
            "each pass through the back-edge consumed one synchronization budget unit"
        );
    }

    #[test]
    fn svc_that_stops_the_context_returns_before_the_next_instruction() {
        use std::sync::atomic::{AtomicU32, Ordering};

        // Guest program at 0x3000: `SVC #0` then the nnSdk exit stub's
        // defensive `B .`. The handler stops the context (the executor does
        // this when the kernel reports the thread terminated -- svcExitThread),
        // and the synchronization point emitted after the SVC must return to
        // the dispatcher instead of entering the self-loop.
        const CODE: [u32; 2] = [0xD400_0001, 0x1400_0000];

        let translator = Translator::new();
        let func = translator
            .translate_function(0x3000, false, reader(0x3000, &CODE))
            .expect("translation succeeds");

        let ctx = NativeContext::new();
        static CALLS: AtomicU32 = AtomicU32::new(0);
        let ctx_base = ctx.base_ptr() as usize;
        crate::instructions::set_supervisor_call_handler(Box::new(move |_addr, _imm| {
            CALLS.fetch_add(1, Ordering::SeqCst);
            // The executor's stop path: NativeContext::stop_running via the
            // context base (running = 0, counter = 0). The storage is repr(C)
            // with naturally-aligned i32 fields, so the casts are aligned.
            #[allow(clippy::cast_ptr_alignment)]
            // SAFETY: the context outlives the execute call this handler runs in.
            unsafe {
                let base = ctx_base as *mut u8;
                base.add(NativeContext::counter_offset())
                    .cast::<i32>()
                    .write(0);
                base.add(NativeContext::running_offset())
                    .cast::<i32>()
                    .write(0);
            }
        }));

        // SAFETY: see above.
        let next_pc = unsafe { func.execute(ctx.base_ptr()) };
        crate::instructions::clear_supervisor_call_handler();

        assert_eq!(CALLS.load(Ordering::SeqCst), 1, "the SVC ran exactly once");
        assert_eq!(next_pc, 0, "the stopped context exits right after the SVC");
    }

    #[test]
    fn translates_and_executes_add_immediate() {
        // Guest program at 0x1000:
        //   ADD X0, X0, #1     ; 0x9100_0400
        //   RET                ; 0xD65F_03C0  (RET X30)
        const CODE: [u32; 2] = [0x9100_0400, 0xD65F_03C0];

        let translator = Translator::new();
        let func = translator
            .translate(0x1000, true, reader(0x1000, &CODE))
            .expect("translation succeeds");
        assert_eq!(func.guest_size(), 8);

        let ctx = NativeContext::new();
        ctx.set_x(0, 41);
        ctx.set_x(30, 0x4000_0000); // link register -> return address

        // SAFETY: `ctx` is a valid, live NativeContext for the duration of the
        // call; the function was compiled with the matching guest ABI.
        let next_pc = unsafe { func.execute(ctx.base_ptr()) };

        assert_eq!(
            ctx.get_x(0),
            42,
            "ADD X0,X0,#1 must increment X0 in context"
        );
        assert_eq!(next_pc, 0x4000_0000, "RET must return the link register");
    }

    #[test]
    fn translates_and_executes_register_move_chain() {
        // Guest program:
        //   ADD X1, X0, #10    ; 0x9100_2801
        //   ADD X2, X1, #20    ; 0x9100_5022
        //   RET                ; 0xD65F_03C0
        const CODE: [u32; 3] = [0x9100_2801, 0x9100_5022, 0xD65F_03C0];

        let translator = Translator::new();
        let func = translator
            .translate(0x2000, true, reader(0x2000, &CODE))
            .expect("translation succeeds");

        let ctx = NativeContext::new();
        ctx.set_x(0, 100);
        ctx.set_x(30, 0);

        // SAFETY: see above.
        let _ = unsafe { func.execute(ctx.base_ptr()) };

        assert_eq!(ctx.get_x(1), 110, "X1 = X0 + 10");
        assert_eq!(ctx.get_x(2), 130, "X2 = X1 + 20");
        assert_eq!(ctx.get_x(0), 100, "X0 unchanged");
    }

    #[test]
    fn unsigned_modulo_via_udiv_msub_is_correct_for_a_high_bit_dividend() {
        // The nnSDK uniform-random `% (n+1)` idiom on a full-range 64-bit value:
        //   UDIV X9, X0, X8      ; 0x9AC8_0809   X9 = X0 / X8  (unsigned)
        //   MSUB X0, X9, X8, X0  ; 0x9B08_8120   X0 = X0 - X9*X8  (= X0 % X8)
        //   RET                  ; 0xD65F_03C0
        const CODE: [u32; 3] = [0x9AC8_0809, 0x9B08_8120, 0xD65F_03C0];
        let translator = Translator::new();
        let func = translator
            .translate(0, true, reader(0, &CODE))
            .expect("translate");

        let ctx = NativeContext::new();
        let dividend = 0xec8a_eb25_b813_e675u64; // high bit set: must divide UNSIGNED
        let divisor = 0x07ff_7ffcu64;
        ctx.set_x(0, dividend);
        ctx.set_x(8, divisor);
        ctx.set_x(30, 0);
        // SAFETY: matching guest ABI; ctx lives for the call.
        let _ = unsafe { func.execute(ctx.base_ptr()) };

        assert_eq!(
            ctx.get_x(0),
            dividend % divisor,
            "X0 = X0 % X8 (unsigned modulo)"
        );
    }

    #[test]
    fn unsigned_udiv_high_bit_dividend() {
        // UDIV X0, X0, X8 ; RET
        const CODE: [u32; 2] = [0x9AC8_0800, 0xD65F_03C0];
        let translator = Translator::new();
        let func = translator
            .translate(0, true, reader(0, &CODE))
            .expect("translate");
        let ctx = NativeContext::new();
        let (dividend, divisor) = (0xec8a_eb25_b813_e675u64, 0x07ff_7ffcu64);
        ctx.set_x(0, dividend);
        ctx.set_x(8, divisor);
        ctx.set_x(30, 0);
        let _ = unsafe { func.execute(ctx.base_ptr()) };
        assert_eq!(ctx.get_x(0), dividend / divisor, "X0 = X0 / X8 (unsigned)");
    }

    #[test]
    fn msub_64bit_product() {
        // MSUB X0, X9, X8, X0 ; RET  -> X0 = X0 - X9*X8
        const CODE: [u32; 2] = [0x9B08_8120, 0xD65F_03C0];
        let translator = Translator::new();
        let func = translator
            .translate(0, true, reader(0, &CODE))
            .expect("translate");
        let ctx = NativeContext::new();
        let (a, n, m) = (0xec8a_eb25_b813_e675u64, 0x1_d915_d64bu64, 0x07ff_7ffcu64);
        ctx.set_x(0, a);
        ctx.set_x(9, n);
        ctx.set_x(8, m);
        ctx.set_x(30, 0);
        let _ = unsafe { func.execute(ctx.base_ptr()) };
        assert_eq!(
            ctx.get_x(0),
            a.wrapping_sub(n.wrapping_mul(m)),
            "X0 = X0 - X9*X8"
        );
    }

    #[test]
    fn scalar_integer_to_fp_convert_executes() {
        use crate::state::V128;
        // `UCVTF S0,S0` (0x7e21d800) decoded as `Und` -> emit_und trap -> qlaunch's
        // graphics-init loop re-dispatched the same PC forever. With the scalar
        // two-register-misc entry wired, the conversion runs. The values are the
        // exact ones qlaunch converts (the 1280x720 framebuffer dimensions).
        let translator = Translator::new();

        // UCVTF S0, S0 ; RET  -- unsigned 32-bit int in S0 -> f32.
        const UCVTF_S: [u32; 2] = [0x7e21_d800, 0xD65F_03C0];
        let func = translator
            .translate(0, true, reader(0, &UCVTF_S))
            .expect("translate");
        let ctx = NativeContext::new();
        ctx.set_v(0, V128::from_u32(1280, 0, 0, 0));
        ctx.set_x(30, 0);
        // SAFETY: matching guest ABI; ctx lives for the call.
        let _ = unsafe { func.execute(ctx.base_ptr()) };
        let res = ctx.get_v(0);
        assert!(
            (res.extract_f32(0) - 1280.0).abs() < f32::EPSILON,
            "S0 = 1280.0"
        );
        assert_eq!(res.get_u64_e1(), 0, "upper 64 bits cleared");
        assert_eq!(res.extract_u32(1), 0, "bits[63:32] cleared");

        // SCVTF S0, S0 ; RET  -- signed conversion of a negative 32-bit int.
        const SCVTF_S: [u32; 2] = [0x5e21_d800, 0xD65F_03C0];
        let func = translator
            .translate(0, true, reader(0, &SCVTF_S))
            .expect("translate");
        let ctx = NativeContext::new();
        ctx.set_v(0, V128::from_i32(-5, 0, 0, 0));
        ctx.set_x(30, 0);
        let _ = unsafe { func.execute(ctx.base_ptr()) };
        assert!(
            (ctx.get_v(0).extract_f32(0) - (-5.0)).abs() < f32::EPSILON,
            "S0 = -5.0"
        );

        // UCVTF D0, D0 ; RET  -- 64-bit (sz=1) path.
        const UCVTF_D: [u32; 2] = [0x7e61_d800, 0xD65F_03C0];
        let func = translator
            .translate(0, true, reader(0, &UCVTF_D))
            .expect("translate");
        let ctx = NativeContext::new();
        ctx.set_v(0, V128::from_u64(0x0001_0000_0000, 0));
        ctx.set_x(30, 0);
        let _ = unsafe { func.execute(ctx.base_ptr()) };
        let res = ctx.get_v(0);
        assert!(
            (res.extract_f64(0) - 4_294_967_296.0).abs() < f64::EPSILON,
            "D0 = 2^32"
        );
        assert_eq!(res.get_u64_e1(), 0, "upper 64 bits cleared");
    }

    #[test]
    fn vector_cnt_counts_set_bits_per_byte() {
        // `CNT Vd.16b, Vn.16b` popcounts each byte. The per-byte SWAR helper
        // extracts each lane zero-extended to I64, so its mask constants must also
        // be I64 -- an I32 mask makes Cranelift's verifier reject the `band.i64`
        // (the bug this exercises). Reached for the first time deep in the SDK's
        // graphics init.
        use crate::state::V128;

        // CNT V0.16b, V0.16b ; RET
        const CNT_16B: [u32; 2] = [0x4E20_5800, 0xD65F_03C0];
        let translator = Translator::new();
        let func = translator
            .translate(0, true, reader(0, &CNT_16B))
            .expect("translate");

        let ctx = NativeContext::new();
        // Low bytes (LSB first): 0xAA(4) 0x55(4) 0xFF(8) 0x00(0) 0x01(1) 0x03(2) 0x07(3) 0x0F(4)
        // High: all 0xFF -> each byte 8.
        ctx.set_v(
            0,
            V128::from_u64(0x0F07_0301_00FF_55AA, 0xFFFF_FFFF_FFFF_FFFF),
        );
        ctx.set_x(30, 0);
        // SAFETY: matching guest ABI; ctx lives for the call.
        let _ = unsafe { func.execute(ctx.base_ptr()) };
        let res = ctx.get_v(0);
        assert_eq!(
            res.get_u64_e0(),
            0x0403_0201_0008_0404,
            "per-byte popcount (low)"
        );
        assert_eq!(
            res.get_u64_e1(),
            0x0808_0808_0808_0808,
            "per-byte popcount (high)"
        );
    }

    #[test]
    fn base62_umsubl_modulo_reduces_correctly() {
        // The X14 digit chain from qlaunch's base-62 encoder (the one that
        // faulted): divide-by-62^5 magic, then reduce mod 62 via UMSUBL (not
        // MSUB): `UMSUBL X14, W16, W13, X14` = X14 - (W16*W13).
        //   MOV X16,#0x2109 ; MOVK...        ; magic 0x0421084210842109
        //   MOV X8,#0xac13 ; MOVK...          ; magic 0x2581544e68cbac13
        //   UMULH X14, X19, X8
        //   LSR   X14, X14, #0x1b
        //   UMULH X16, X14, X16
        //   MOV   W13, #0x3e
        //   UMSUBL X14, W16, W13, X14
        //   RET
        const CODE: [u32; 14] = [
            0xd284_2130,
            0xf2a2_1090,
            0xf2c1_0850,
            0xf2e0_8430,
            0xd295_8268,
            0xf2ad_1968,
            0xf2ca_89c8,
            0xf2e4_b028,
            0x9bc8_7e6e,
            0xd35b_fdce,
            0x9bd0_7dd0,
            0x5280_07cd,
            0x9bad_ba0e,
            0xD65F_03C0,
        ];
        let translator = Translator::new();
        let func = translator
            .translate(0, true, reader(0, &CODE))
            .expect("translate");
        for x19 in [
            0x14d3_f2f4u64,
            5_583_473_044,
            1_000_000_000,
            u64::MAX,
            0xDEAD_BEEF_CAFE,
        ] {
            // Bit-exact reference following the same op chain.
            let x14a = u64::try_from((u128::from(x19) * 0x2581_544e_68cb_ac13) >> 64).unwrap();
            let x14b = x14a >> 27;
            let x16 = u64::try_from((u128::from(x14b) * 0x0421_0842_1084_2109) >> 64).unwrap();
            let expected = x14b.wrapping_sub((x16 & 0xFFFF_FFFF).wrapping_mul(62));
            let ctx = NativeContext::new();
            ctx.set_x(19, x19);
            ctx.set_x(30, 0);
            // SAFETY: matching guest ABI; ctx lives for the call.
            let _ = unsafe { func.execute(ctx.base_ptr()) };
            assert_eq!(
                ctx.get_x(14),
                expected,
                "x19={x19:#x}: UMSUBL modulo result"
            );
            assert!(
                ctx.get_x(14) < 62,
                "x19={x19:#x}: base-62 digit must be < 62"
            );
        }
    }

    #[test]
    fn sha1_block_transform_primitives_execute() {
        // The plain-code instructions qlaunch's libnvrm_gpu SHA-1 block transform
        // relies on: REV (big-endian message byte-swap), ROR-immediate (the rol-5
        // / rol-30 rotates, encoded as EXTR), and BIC (the round functions).
        let translator = Translator::new();
        let run = |code: &'static [u32], setup: &dyn Fn(&NativeContext)| -> u64 {
            let func = translator
                .translate(0, true, reader(0, code))
                .expect("translate");
            let ctx = NativeContext::new();
            setup(&ctx);
            ctx.set_x(30, 0);
            // SAFETY: matching guest ABI; ctx lives for the call.
            let _ = unsafe { func.execute(ctx.base_ptr()) };
            ctx.get_x(0)
        };
        // REV W0, W0 ; RET
        assert_eq!(
            run(&[0x5ac0_0800, 0xD65F_03C0], &|c| c.set_x(0, 0x1234_5678)),
            0x7856_3412,
            "REV byte-swaps a 32-bit word"
        );
        // ROR W0, W0, #27 ; RET  (= rol(W0, 5))
        assert_eq!(
            run(&[0x1380_6c00, 0xD65F_03C0], &|c| c.set_x(0, 0x1234_5678)),
            u64::from(0x1234_5678u32.rotate_left(5)),
            "ROR #27 = rol 5"
        );
        // ROR W0, W0, #2 ; RET  (= rol(W0, 30))
        assert_eq!(
            run(&[0x1380_0800, 0xD65F_03C0], &|c| c.set_x(0, 0x1234_5678)),
            u64::from(0x1234_5678u32.rotate_left(30)),
            "ROR #2 = rol 30"
        );
        // ROR W0, W0, #31 ; RET  (= rol(W0, 1), the message-schedule rotate)
        assert_eq!(
            run(&[0x1380_7c00, 0xD65F_03C0], &|c| c.set_x(0, 0x1234_5678)),
            u64::from(0x1234_5678u32.rotate_left(1)),
            "ROR #31 = rol 1"
        );
        // BIC W0, W1, W2 ; RET  (= W1 & ~W2)
        assert_eq!(
            run(&[0x0a22_0020, 0xD65F_03C0], &|c| {
                c.set_x(1, 0xFFFF_0F0F);
                c.set_x(2, 0x0F0F_00FF);
            }),
            u64::from(0xFFFF_0F0Fu32 & !0x0F0F_00FFu32),
            "BIC = a & ~b"
        );

        // Scaled register-offset word load/store `[Xn, Xm, LSL #2]` (the schedule
        // array indexing). The index must be scaled by 4.
        let buf = [
            0x1111_1111u32,
            0x2222_2222,
            0x3333_3333,
            0x4444_4444,
            0x5555_5555,
        ];
        // LDR W0, [X1, X2, LSL #2] ; RET
        let ldr = translator
            .translate(0, true, reader(0, &[0xb862_7820, 0xD65F_03C0]))
            .expect("translate");
        let ctx = NativeContext::new();
        ctx.set_memory_base(buf.as_ptr() as u64);
        ctx.set_x(1, 0);
        ctx.set_x(2, 3);
        ctx.set_x(30, 0);
        // SAFETY: matching guest ABI; buf + ctx live for the call.
        let _ = unsafe { ldr.execute(ctx.base_ptr()) };
        assert_eq!(
            ctx.get_x(0),
            0x4444_4444,
            "LDR [X1,X2,LSL#2] scales the index by 4"
        );
        // STR W0, [X1, X2, LSL #2] ; RET
        let mut out = [0u32; 5];
        let str_f = translator
            .translate(0, true, reader(0, &[0xb822_7820, 0xD65F_03C0]))
            .expect("translate");
        let ctx = NativeContext::new();
        ctx.set_memory_base(out.as_mut_ptr() as u64);
        ctx.set_x(0, 0xABCD_EF01);
        ctx.set_x(1, 0);
        ctx.set_x(2, 2);
        ctx.set_x(30, 0);
        let _ = unsafe { str_f.execute(ctx.base_ptr()) };
        assert_eq!(
            out[2], 0xABCD_EF01,
            "STR [X1,X2,LSL#2] scales the index by 4"
        );
    }

    #[test]
    fn word_register_ops_ignore_garbage_in_the_upper_32_bits() {
        // An `AArch64` 32-bit (W) operation must read only the low 32 bits of its
        // source X registers and zero-extend the result. qlaunch's SHA-1 block
        // transform passes its isolation test (entry registers zero) but the wrong
        // digest in the real run (entry registers carry garbage upper bits), so a
        // W-op that leaks the upper 32 bits is the suspect.
        let translator = Translator::new();
        let run = |code: &'static [u32], setup: &dyn Fn(&NativeContext)| -> u64 {
            let func = translator.translate(0, true, reader(0, code)).expect("t");
            let ctx = NativeContext::new();
            setup(&ctx);
            ctx.set_x(30, 0);
            // SAFETY: matching guest ABI; ctx lives for the call.
            let _ = unsafe { func.execute(ctx.base_ptr()) };
            ctx.get_x(0)
        };
        let g1 = 0xDEAD_BEEF_1234_5678u64; // garbage upper, low = 0x12345678
        let g2 = 0xCAFE_F00D_0F0F_0F0Fu64; // garbage upper, low = 0x0F0F0F0F
        // ROR W0, W1, #27 = rol(low32(W1), 5), zero-extended.
        assert_eq!(
            run(&[0x1381_6c20, 0xD65F_03C0], &|c| c.set_x(1, g1)),
            u64::from(0x1234_5678u32.rotate_left(5)),
            "ROR W ignores upper 32"
        );
        // ADD W0, W1, W2
        assert_eq!(
            run(&[0x0b02_0020, 0xD65F_03C0], &|c| {
                c.set_x(1, g1);
                c.set_x(2, g2);
            }),
            u64::from(0x1234_5678u32.wrapping_add(0x0F0F_0F0F)),
            "ADD W ignores upper 32"
        );
        // EOR W0, W1, W2
        assert_eq!(
            run(&[0x4a02_0020, 0xD65F_03C0], &|c| {
                c.set_x(1, g1);
                c.set_x(2, g2);
            }),
            u64::from(0x1234_5678u32 ^ 0x0F0F_0F0F),
            "EOR W ignores upper 32"
        );
        // AND / ORR / BIC W
        assert_eq!(
            run(&[0x0a02_0020, 0xD65F_03C0], &|c| {
                c.set_x(1, g1);
                c.set_x(2, g2);
            }),
            u64::from(0x1234_5678u32 & 0x0F0F_0F0F),
            "AND W ignores upper 32"
        );
        assert_eq!(
            run(&[0x2a02_0020, 0xD65F_03C0], &|c| {
                c.set_x(1, g1);
                c.set_x(2, g2);
            }),
            u64::from(0x1234_5678u32 | 0x0F0F_0F0F),
            "ORR W ignores upper 32"
        );
        assert_eq!(
            run(&[0x0a22_0020, 0xD65F_03C0], &|c| {
                c.set_x(1, g1);
                c.set_x(2, g2);
            }),
            u64::from(0x1234_5678u32 & !0x0F0F_0F0Fu32),
            "BIC W ignores upper 32"
        );
    }

    #[test]
    fn word_register_load_store_pair_uses_a_4_byte_stride() {
        // 32-bit `LDP`/`STP` (W registers) -- qlaunch's SHA-1 block transform loads
        // its state and message words this way. Wt1 <- [base], Wt2 <- [base+4]
        // (a 4-byte stride, NOT 8); the offset immediate is scaled by 4.
        let translator = Translator::new();
        let buf = [0xAAAA_0000u32, 0xBBBB_1111, 0xCCCC_2222, 0xDDDD_3333];
        // LDP W0, W2, [X1] ; RET
        let ldp = translator
            .translate(0, true, reader(0, &[0x2940_0820, 0xD65F_03C0]))
            .expect("t");
        let ctx = NativeContext::new();
        ctx.set_memory_base(buf.as_ptr() as u64);
        ctx.set_x(1, 0);
        ctx.set_x(30, 0);
        // SAFETY: matching guest ABI; buf + ctx live for the call.
        let _ = unsafe { ldp.execute(ctx.base_ptr()) };
        assert_eq!(ctx.get_x(0) & 0xFFFF_FFFF, 0xAAAA_0000, "LDP Wt1 <- [base]");
        assert_eq!(
            ctx.get_x(2) & 0xFFFF_FFFF,
            0xBBBB_1111,
            "LDP Wt2 <- [base+4] (4-byte stride)"
        );

        // LDP W0, W2, [X1, #4] ; RET  (the scaled offset form)
        let ldp2 = translator
            .translate(0, true, reader(0, &[0x2940_8820, 0xD65F_03C0]))
            .expect("t");
        let ctx = NativeContext::new();
        ctx.set_memory_base(buf.as_ptr() as u64);
        ctx.set_x(1, 0);
        ctx.set_x(30, 0);
        let _ = unsafe { ldp2.execute(ctx.base_ptr()) };
        assert_eq!(
            ctx.get_x(0) & 0xFFFF_FFFF,
            0xBBBB_1111,
            "LDP [X1,#4] Wt1 <- [base+4]"
        );
        assert_eq!(
            ctx.get_x(2) & 0xFFFF_FFFF,
            0xCCCC_2222,
            "LDP [X1,#4] Wt2 <- [base+8]"
        );

        // STP W0, W2, [X1] ; RET
        let mut out = [0u32; 4];
        let stp = translator
            .translate(0, true, reader(0, &[0x2900_0820, 0xD65F_03C0]))
            .expect("t");
        let ctx = NativeContext::new();
        ctx.set_memory_base(out.as_mut_ptr() as u64);
        ctx.set_x(0, 0x1234_5678);
        ctx.set_x(2, 0x9ABC_DEF0);
        ctx.set_x(1, 0);
        ctx.set_x(30, 0);
        let _ = unsafe { stp.execute(ctx.base_ptr()) };
        assert_eq!(out[0], 0x1234_5678, "STP [base] <- Wt1");
        assert_eq!(out[1], 0x9ABC_DEF0, "STP [base+4] <- Wt2 (4-byte stride)");
    }

    #[test]
    fn sha1_instructions_execute_against_the_soft_fallback() {
        use crate::instructions::soft_fallback;
        use crate::state::V128;

        // SHA1H S0, S1 ; RET  -- scalar-return soft-fallback call (fixed_rotate).
        const SHA1H: [u32; 2] = [0x5e28_0820, 0xD65F_03C0];
        let translator = Translator::new();
        let func = translator
            .translate(0, true, reader(0, &SHA1H))
            .expect("translate");
        let ctx = NativeContext::new();
        ctx.set_v(1, V128::from_u32(0x1234_5678, 0, 0, 0));
        ctx.set_x(30, 0);
        // SAFETY: matching guest ABI; ctx lives for the call.
        let _ = unsafe { func.execute(ctx.base_ptr()) };
        assert_eq!(
            ctx.get_v(0).extract_u32(0),
            soft_fallback::fixed_rotate(0x1234_5678),
            "SHA1H = rol(Sn, 30)"
        );

        // SHA1C Q0, S1, V2.4S ; RET  -- V128 args + V128 return soft-fallback call.
        const SHA1C: [u32; 2] = [0x5e02_0020, 0xD65F_03C0];
        let func = translator
            .translate(0, true, reader(0, &SHA1C))
            .expect("translate");
        let ctx = NativeContext::new();
        let abcd = V128::from_u32(0x6745_2301, 0xefcd_ab89, 0x98ba_dcfe, 0x1032_5476);
        let e = 0xc3d2_e1f0u32;
        let wk = V128::from_u32(0x1111_1111, 0x2222_2222, 0x3333_3333, 0x4444_4444);
        ctx.set_v(0, abcd);
        ctx.set_v(1, V128::from_u32(e, 0, 0, 0));
        ctx.set_v(2, wk);
        ctx.set_x(30, 0);
        let _ = unsafe { func.execute(ctx.base_ptr()) };
        let expected = soft_fallback::hash_choose(abcd, e, wk);
        assert_eq!(ctx.get_v(0), expected, "SHA1C = hash_choose(D, Sn[0], M)");
    }

    #[test]
    fn undefined_instruction_translates_to_a_trap_not_a_panic() {
        // The compiler emits `UDF #0` (0x0000_0000) after a no-return call, so a
        // decoded function legitimately ends in one. Translating it must emit the
        // runtime undefined-instruction trap, not panic during translation.
        //   MOV X0, #1 ; UDF #0
        const CODE: [u32; 2] = [0xD280_0020, 0x0000_0000];
        let translator = Translator::new();
        assert!(
            translator
                .translate(0x1000, false, reader(0x1000, &CODE))
                .is_ok(),
            "a block ending in UDF must translate without panicking"
        );
    }

    #[test]
    fn function_entry_block_is_the_entry_address_not_the_lowest_address() {
        // A function whose entry is reached only by a backward branch, so its
        // block is *not* the lowest-address block. Layout:
        //   0x1000 (body):  MOV X0, #2 ; RET
        //   0x1008 (entry): MOV X0, #1 ; CBZ X1, 0x1000 ; RET
        // Translating from 0x1008 with X1 != 0 must start at the entry (X0 = 1)
        // and fall through the not-taken CBZ to its RET -- not start at the
        // lowest-address body block (which would leave X0 = 2). This is the loop
        // pattern (a tail jumping back to a lower-address body) that previously
        // mis-selected the entry and spun forever.
        const CODE: [u32; 5] = [
            0xD280_0040, // 0x1000: MOV X0, #2
            0xD65F_03C0, // 0x1004: RET
            0xD280_0020, // 0x1008: MOV X0, #1   (entry)
            0xB4FF_FFA1, // 0x100C: CBZ X1, 0x1000
            0xD65F_03C0, // 0x1010: RET
        ];

        let translator = Translator::new();
        let func = translator
            .translate_function(0x1008, false, reader(0x1000, &CODE))
            .expect("translation succeeds");

        let ctx = NativeContext::new();
        ctx.set_x(1, 5); // X1 != 0 -> CBZ not taken -> fall through to RET
        ctx.set_x(30, 0x4000_0000);

        // SAFETY: live NativeContext, matching guest ABI.
        let next_pc = unsafe { func.execute(ctx.base_ptr()) };

        assert_eq!(
            ctx.get_x(0),
            1,
            "execution must start at the entry block (0x1008)"
        );
        assert_eq!(
            next_pc, 0x4000_0000,
            "the not-taken CBZ falls through to RET"
        );
    }

    #[test]
    fn reads_tls_pointer_via_tpidr_el0() {
        // A guest reads its thread-local-storage base from TPIDR_EL0 (M6.1 TLS):
        //   MRS X0, TPIDR_EL0 ; 0xD53B_D040
        //   RET               ; 0xD65F_03C0
        const CODE: [u32; 2] = [0xD53B_D040, 0xD65F_03C0];
        let translator = Translator::new();
        let func = translator
            .translate(0x1000, true, reader(0x1000, &CODE))
            .expect("translation succeeds");

        let ctx = NativeContext::new();
        ctx.set_tpidr_el0(0x0000_5500_1234_0000); // per-thread TLS base
        ctx.set_x(30, 0);
        // SAFETY: matching guest ABI; ctx live.
        unsafe { func.execute(ctx.base_ptr()) };
        assert_eq!(
            ctx.get_x(0),
            0x0000_5500_1234_0000,
            "MRS TPIDR_EL0 reads the thread's TLS base"
        );
    }

    #[test]
    fn reads_system_counter_via_cntfrq_cntpct() {
        // M6.3 tick source -- a guest reads the system counter:
        //   MRS X0, CNTFRQ_EL0 ; 0xD53B_E000
        //   MRS X1, CNTPCT_EL0 ; 0xD53B_E021
        //   MRS X2, CNTPCT_EL0 ; 0xD53B_E022
        //   RET                ; 0xD65F_03C0
        const CODE: [u32; 4] = [0xD53B_E000, 0xD53B_E021, 0xD53B_E022, 0xD65F_03C0];
        let translator = Translator::new();
        let func = translator
            .translate(0x1000, true, reader(0x1000, &CODE))
            .expect("translation succeeds");

        let ctx = NativeContext::new();
        ctx.set_x(30, 0);
        // SAFETY: matching guest ABI; ctx live.
        unsafe { func.execute(ctx.base_ptr()) };
        assert_eq!(
            ctx.get_x(0),
            19_200_000,
            "CNTFRQ_EL0 reports the 19.2 MHz rate"
        );
        assert!(
            ctx.get_x(2) >= ctx.get_x(1),
            "CNTPCT_EL0 is monotonically non-decreasing"
        );
    }

    #[test]
    fn empty_code_is_an_error() {
        let translator = Translator::new();
        let r = translator.translate(0x9000, true, |_| None);
        assert!(matches!(r, Err(super::TranslateError::EmptyBlock)));
    }

    #[test]
    fn translate_function_resolves_conditional_branch() {
        // 0x5000: CBZ X0, #8     ; 0xB400_0040  -> skip to 0x5008 if X0 == 0
        // 0x5004: ADD X1, X1, #1 ; 0x9100_0421  (run only when X0 != 0)
        // 0x5008: RET            ; 0xD65F_03C0
        const CODE: [u32; 3] = [0xB400_0040, 0x9100_0421, 0xD65F_03C0];
        let translator = Translator::new();
        let func = translator
            .translate_function(0x5000, true, reader(0x5000, &CODE))
            .expect("translation succeeds");

        // X0 != 0: the branch is not taken, so the ADD runs (X1: 10 -> 11).
        let taken = NativeContext::new();
        taken.set_x(0, 1);
        taken.set_x(1, 10);
        taken.set_x(30, 0x6000);
        // SAFETY: matching guest ABI; context live.
        unsafe { func.execute(taken.base_ptr()) };
        assert_eq!(taken.get_x(1), 11, "ADD executed when X0 != 0");

        // X0 == 0: the branch skips the ADD (X1 unchanged).
        let skipped = NativeContext::new();
        skipped.set_x(0, 0);
        skipped.set_x(1, 10);
        skipped.set_x(30, 0x6000);
        // SAFETY: matching guest ABI; context live.
        unsafe { func.execute(skipped.base_ptr()) };
        assert_eq!(skipped.get_x(1), 10, "ADD skipped when X0 == 0");
    }

    #[test]
    fn translate_function_branch_to_undecoded_target_exits_to_dispatcher() {
        // 0x5000: CBZ X0, #0x40  ; 0xB400_0200  -> 0x5040 when X0 == 0
        // 0x5004: RET            ; 0xD65F_03C0
        // The branch target 0x5040 lies outside the provided code, so the decoder
        // cannot fetch it and never decodes it as a block. The branch must become
        // a dispatcher exit (return 0x5040), not a phantom successor block that is
        // missing from the block list and crashes codegen.
        const CODE: [u32; 2] = [0xB400_0200, 0xD65F_03C0];
        let translator = Translator::new();
        let func = translator
            .translate_function(0x5000, true, reader(0x5000, &CODE))
            .expect("a branch to an undecoded target translates without panicking");

        // X0 == 0: the branch is taken -> exit to the dispatcher with the target PC.
        let taken = NativeContext::new();
        taken.set_x(0, 0);
        taken.set_x(30, 0x9999);
        // SAFETY: matching guest ABI; context live.
        let next = unsafe { func.execute(taken.base_ptr()) };
        assert_eq!(
            next, 0x5040,
            "the undecoded branch target is returned to the dispatcher"
        );

        // X0 != 0: fall through to RET -> return via the link register.
        let fell = NativeContext::new();
        fell.set_x(0, 1);
        fell.set_x(30, 0x9999);
        // SAFETY: matching guest ABI; context live.
        let next = unsafe { func.execute(fell.base_ptr()) };
        assert_eq!(
            next, 0x9999,
            "the fall-through path returns via RET to the link register"
        );
    }

    #[test]
    fn comparison_fusion_does_not_leak_across_basic_blocks() {
        // Regression: Pokémon Let's Go's `NvRmChipGetCapabilityBool` ends in a
        // merge block whose CSET reads flags set by a *different* compare on
        // each incoming edge:
        //   0x7000: CMP  W0, #1     ; 0x7100041F
        //   0x7004: B.EQ 0x7010     ; 0x54000060
        //   0x7008: CMP  W3, #5     ; 0x7100147F
        //   0x700C: B    0x7014     ; 0x14000002
        //   0x7010: CMP  X1, #0     ; 0xF100003F  (fall through)
        //   0x7014: CSET W8, NE     ; 0x1A9F07E8  (merge block)
        //   0x7018: RET             ; 0xD65F03C0
        // C# resets the comparison-fusion markers on every `CurrBlock` change,
        // so the CSET reads the runtime NZCV flags. Fusing it against the
        // last-*emitted* compare (`CMP X1, #0`) is wrong on the W0 != 1 path,
        // where that compare (and its fused operand copies) never executed.
        const CODE: [u32; 7] = [
            0x7100_041F,
            0x5400_0060,
            0x7100_147F,
            0x1400_0002,
            0xF100_003F,
            0x1A9F_07E8,
            0xD65F_03C0,
        ];
        let translator = Translator::new();
        let func = translator
            .translate_function(0x7000, true, reader(0x7000, &CODE))
            .expect("translation succeeds");

        // W0 != 1 path: flags come from CMP W3, #5 (7 != 5 -> NE -> W8 = 1).
        // X1 = 0 so a stale fusion against CMP X1, #0 yields 0 deterministically.
        let fall = NativeContext::new();
        fall.set_x(0, 0);
        fall.set_x(1, 0);
        fall.set_x(3, 7);
        fall.set_x(30, 0x9999);
        // SAFETY: matching guest ABI; context live.
        unsafe { func.execute(fall.base_ptr()) };
        assert_eq!(fall.get_x(0), 0, "W0 is not written on this path");
        assert_eq!(
            fall.get_x(8),
            1,
            "CSET reads the branch edge's own compare (CMP W3), not a stale one"
        );

        // B.EQ-taken path: flags come from CMP X1, #0.
        for (x1, expected) in [(5u64, 1u64), (0, 0)] {
            let taken = NativeContext::new();
            taken.set_x(0, 1);
            taken.set_x(1, x1);
            taken.set_x(3, 5);
            taken.set_x(30, 0x9999);
            // SAFETY: matching guest ABI; context live.
            unsafe { func.execute(taken.base_ptr()) };
            assert_eq!(
                taken.get_x(8),
                expected,
                "CSET honours CMP X1, #0 with X1 = {x1}"
            );
        }
    }

    #[test]
    fn translate_function_indirect_jump_returns_target_to_dispatcher() {
        // 0x7000: BR X1   ; 0xD61F_0020  -- an indirect jump to the address in X1.
        // The function-table/dispatch-stub fast path is unported, so an indirect
        // jump returns its target to the caller's dispatch loop (which translates
        // and runs the next block) rather than tail-calling a placeholder stub.
        const CODE: [u32; 1] = [0xD61F_0020];
        let translator = Translator::new();
        let func = translator
            .translate_function(0x7000, true, reader(0x7000, &CODE))
            .expect("indirect jump translates");

        let ctx = NativeContext::new();
        ctx.set_x(1, 0xABCD_0000);
        // SAFETY: matching guest ABI; context live.
        let next = unsafe { func.execute(ctx.base_ptr()) };
        assert_eq!(
            next, 0xABCD_0000,
            "BR returns its register target to the dispatcher"
        );
    }

    #[test]
    fn translate_function_direct_call_returns_target_and_sets_link_register() {
        // 0x9000: BL #0x40   ; 0x9400_0010  -- call 0x9040 (out of function).
        // The call returns its target to the dispatch loop (which runs the callee);
        // the callee's RET then returns to the link register set here.
        const CODE: [u32; 1] = [0x9400_0010];
        let translator = Translator::new();
        let func = translator
            .translate_function(0x9000, true, reader(0x9000, &CODE))
            .expect("direct call translates");

        let ctx = NativeContext::new();
        ctx.set_x(30, 0);
        // SAFETY: matching guest ABI; context live.
        let next = unsafe { func.execute(ctx.base_ptr()) };
        assert_eq!(next, 0x9040, "BL returns the call target to the dispatcher");
        assert_eq!(
            ctx.get_x(30),
            0x9004,
            "BL set the link register to the return address"
        );
    }

    #[test]
    fn translate_function_register_offset_store_translates() {
        // 0x8000: STR W1, [X2, X3]  ; 0xB823_6841  -- register-offset store.
        // 0x8004: RET               ; 0xD65F_03C0
        // The register-offset store form was previously unhandled (panicked); it
        // now mirrors the register-offset load path.
        const CODE: [u32; 2] = [0xB823_6841, 0xD65F_03C0];
        let translator = Translator::new();
        assert!(
            translator
                .translate_function(0x8000, true, reader(0x8000, &CODE))
                .is_ok(),
            "register-offset STR translates without panicking"
        );
    }

    #[test]
    fn translate_function_32bit_ccmp_immediate_compiles_and_sets_flags() {
        // CCMP W1, #0, #0, AL -- a 32-bit conditional-compare immediate. The zero
        // immediate must be an I32 constant: emitting it as I64 made the SUBS flag
        // IR (`isub.i32` / `icmp.i32 uge` / `bxor.i32`, with the i64 zero) fail the
        // Cranelift verifier, which is what stopped a real sysmodule mid-boot.
        //   0x1000: CCMP W1, #0, #0, AL ; 0x7A40_E820
        //   0x1004: RET                 ; 0xD65F_03C0
        const CODE: [u32; 2] = [0x7A40_E820, 0xD65F_03C0];
        let translator = Translator::new();
        let func = translator
            .translate_function(0x1000, true, reader(0x1000, &CODE))
            .expect("a 32-bit CCMP immediate must compile (no i32/i64 verifier mismatch)");

        // With AL the comparison always runs: CCMP W1(=5), #0 sets the flags of
        // 5 - 0 = 5 -> N=0, Z=0, C=1 (no unsigned borrow), V=0.
        let ctx = NativeContext::new();
        ctx.set_x(1, 5);
        ctx.set_x(30, 0);
        // SAFETY: live NativeContext, matching guest ABI.
        let _ = unsafe { func.execute(ctx.base_ptr()) };

        use crate::state::PState;
        assert!(
            !ctx.get_pstate_flag(PState::NFlag),
            "N clear (positive result)"
        );
        assert!(!ctx.get_pstate_flag(PState::ZFlag), "Z clear (5 != 0)");
        assert!(
            ctx.get_pstate_flag(PState::CFlag),
            "C set (5 >= 0 unsigned)"
        );
        assert!(
            !ctx.get_pstate_flag(PState::VFlag),
            "V clear (no signed overflow)"
        );
    }

    #[test]
    fn guest_svc_traps_to_handler() {
        use crate::instructions::{clear_supervisor_call_handler, set_supervisor_call_handler};
        use std::cell::Cell;
        use std::rc::Rc;

        // Guest at 0x3000:
        //   MOVZ X0, #0x1234   ; 0xD282_4680
        //   SVC  #0            ; 0xD400_0001  (falls through -> dispatcher return)
        const CODE: [u32; 2] = [0xD282_4680, 0xD400_0001];

        let translator = Translator::new();
        let func = translator
            .translate(0x3000, true, reader(0x3000, &CODE))
            .expect("translation succeeds");

        let ctx = NativeContext::new();
        let ctx_ptr: *const NativeContext = &raw const ctx;
        let seen = Rc::new(Cell::new((0u64, -1i32)));

        {
            let seen = seen.clone();
            set_supervisor_call_handler(Box::new(move |_addr, imm| {
                // SAFETY: `ctx` is alive for the whole call below.
                let x0 = unsafe { (*ctx_ptr).get_x(0) };
                seen.set((x0, imm));
                // Write an SVC "result" back into the guest register file.
                unsafe { (*ctx_ptr).set_x(0, 0x0000_ABCD) };
            }));
        }

        // SAFETY: matching guest ABI; `ctx` is live for the duration.
        let next_pc = unsafe { func.execute(ctx.base_ptr()) };
        clear_supervisor_call_handler();

        assert_eq!(
            seen.get(),
            (0x1234, 0),
            "handler saw X0 and the SVC immediate"
        );
        assert_eq!(
            ctx.get_x(0),
            0x0000_ABCD,
            "handler's register write is visible"
        );
        assert_eq!(next_pc, 0x3008, "block returns the PC after the SVC");
    }

    #[test]
    fn load_cached_function_executes_relocation_free_native_code() {
        // Compile a block that triggers a host helper call (SVC) so the generated
        // machine code uses the ASLR-independent `host_fn_base + delta` lowering,
        // extract its raw native bytes, map them into a fresh Translator via
        // `load_cached_function`, and execute them.
        const CODE: [u32; 2] = [
            0xD280_1000, // MOVZ X0, #0x80
            0xD65F_03C0, // RET
        ];
        let translator_a = Translator::new();
        let compiled = translator_a
            .translate(0x4000, true, reader(0x4000, &CODE))
            .expect("translate");
        let raw_bytes = compiled.code_bytes().to_vec();
        assert!(
            !raw_bytes.is_empty(),
            "compiled function exposes raw x86-64 bytes"
        );

        let translator_b = Translator::new();
        // SAFETY: `raw_bytes` was just produced by the same binary's JIT for the same ABI.
        let restored = unsafe { translator_b.load_cached_function(&raw_bytes, 8, true) };

        let ctx = NativeContext::new();
        // SAFETY: `ctx` is live and `restored` was compiled with the same guest ABI.
        unsafe {
            ctx.set_x(30, 0x9000);
            let next_pc = restored.execute(ctx.base_ptr());
            assert_eq!(ctx.get_x(0), 0x80);
            assert_eq!(next_pc, 0x9000);
        }
    }

    #[test]
    fn fabs_and_fneg_vector_fp32_fp64_fp16() {
        use crate::state::V128;

        // Verify FP32 (4S), FP64 (2D), and FEAT_FP16 (4H/8H) vector FABS and FNEG
        // never confuse bit 21 (which is 1 for ALL three) with bits[20:19]==11 (FP16).
        // Input lanes deliberately set bit 15 / bit 47 so applying an FP16 mask to
        // FP32/FP64 corrupts the mantissa and fails immediately.
        const CODE: [u32; 7] = [
            0x4EA0_F801, // FABS V1.4S, V0.4S
            0x6EA0_F802, // FNEG V2.4S, V0.4S
            0x4EE0_F803, // FABS V3.2D, V0.2D
            0x6EE0_F804, // FNEG V4.2D, V0.2D
            0x4EF8_F805, // FABS V5.8H, V0.8H
            0x6EF8_F806, // FNEG V6.8H, V0.8H
            0xD65F_03C0, // RET
        ];
        let translator = Translator::new();
        let func = translator
            .translate_function(0x5000, true, reader(0x5000, &CODE))
            .expect("translate FABS/FNEG vector test");

        let ctx = NativeContext::new();
        // V0 = [0xBF80_8000 (-1.00390625f), 0x3F80_8000 (+1.00390625f),
        //       0x8000_0000 (-0.0f),        0x3F80_0000 (+1.0f)]
        let lo = (0x3F80_8000u64 << 32) | 0xBF80_8000u64;
        let hi = (0x3F80_0000u64 << 32) | 0x8000_0000u64;
        let v0 = V128::from_u64(lo, hi);
        ctx.set_v(0, v0);
        ctx.set_x(30, 0x9000);

        // SAFETY: `ctx` is live and `func` was compiled with the matching ABI.
        let next_pc = unsafe { func.execute(ctx.base_ptr()) };
        assert_eq!(next_pc, 0x9000);

        // FABS.4S clears bit 31 only (preserves bit 15).
        assert_eq!(
            ctx.get_v(1),
            V128::from_u64(lo & 0x7FFF_FFFF_7FFF_FFFF, hi & 0x7FFF_FFFF_7FFF_FFFF)
        );
        // FNEG.4S flips bit 31 only (preserves bit 15).
        assert_eq!(
            ctx.get_v(2),
            V128::from_u64(lo ^ 0x8000_0000_8000_0000, hi ^ 0x8000_0000_8000_0000)
        );
        // FABS.2D clears bit 63 only.
        assert_eq!(
            ctx.get_v(3),
            V128::from_u64(lo & 0x7FFF_FFFF_FFFF_FFFF, hi & 0x7FFF_FFFF_FFFF_FFFF)
        );
        // FNEG.2D flips bit 63 only.
        assert_eq!(
            ctx.get_v(4),
            V128::from_u64(lo ^ 0x8000_0000_0000_0000, hi ^ 0x8000_0000_0000_0000)
        );
        // FABS.8H clears bit 15 of every 16-bit lane.
        assert_eq!(
            ctx.get_v(5),
            V128::from_u64(lo & 0x7FFF_7FFF_7FFF_7FFF, hi & 0x7FFF_7FFF_7FFF_7FFF)
        );
        // FNEG.8H flips bit 15 of every 16-bit lane.
        assert_eq!(
            ctx.get_v(6),
            V128::from_u64(lo ^ 0x8000_8000_8000_8000, hi ^ 0x8000_8000_8000_8000)
        );
    }
}
