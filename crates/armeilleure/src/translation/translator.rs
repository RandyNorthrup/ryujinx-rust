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
    Block, Condition, INSTRUCTION_SIZE, InstName, OpCodeTable, OpCodeTableArm32,
    decode_a32_function, decode_function, decode_function_across_calls, decode_single_block,
    direct_branch_target,
};
use crate::instructions::{
    check_synchronization, emit_br_to_case, emit_cond_branch, try_emit_exclusive_rmw,
};
use crate::intermediate_repr::{BasicBlockFrequency, Comparison, OperandType, RegisterType};
use crate::state::{Aarch32Mode, NativeContext};
use crate::translation::cache::{JitCache, JitCacheError};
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

    let lbl_exit = ctx.ctx.label();

    let native_ctx = ctx.ctx.load_argument(OperandType::I64, 0);
    let count_addr = ctx.ctx.add(native_ctx, count_offs);
    let count = ctx.ctx.load(OperandType::I32, count_addr);
    let one = ctx.ctx.const_i32(1);
    let decremented = ctx.ctx.subtract(count, one);
    ctx.ctx.store(count_addr, decremented);

    // Hot path (single branch): budget remaining -> continue directly.
    // Matches the original contract: budget `N` allows `N` passes before the
    // `(N + 1)`-th pass drops below zero and calls `check_synchronization`
    // (a stopped context with `counter == 0` hits `-1 < 0` immediately).
    let zero = ctx.ctx.const_i32(0);
    ctx.ctx.branch_if(
        lbl_exit,
        decremented,
        zero,
        Comparison::GreaterOrEqual,
        BasicBlockFrequency::Default,
    );

    // Cold path: budget exhausted (or stopped with counter == 0) -- ask the
    // host whether to keep running.
    #[allow(clippy::cast_possible_wrap)]
    let fn_addr = ctx
        .ctx
        .const_i64(check_synchronization as *const () as usize as i64);
    let running = ctx.ctx.call(fn_addr, OperandType::I32, &[native_ctx]);
    ctx.ctx
        .branch_if_true(lbl_exit, running, BasicBlockFrequency::Cold);

    // Stopped: return 0 to the dispatcher (C# `context.Return(Const(0L))`).
    let zero_pc = ctx.ctx.const_i64(0);
    ctx.emit_function_return(zero_pc);

    ctx.ctx.mark_label(lbl_exit, BasicBlockFrequency::Default);
}

/// Upper bound on instructions decoded into one Tier-1 (`high_cq = true`) unit.
/// 1024 instructions keeps large hot inner loops (such as archive decompression
/// workers) and native guest calls in a single Cranelift CFG with cross-loop
/// guest register promotion instead of splitting mid-loop across dispatcher exits.
const MAX_BLOCK_INSTRUCTIONS: usize = 1024;
/// Upper bound on the instructions a Tier-1 unit entered at the return address of
/// a call decodes before it stops following further calls.
///
/// Such units serve functions whose native frames unwound to the dispatcher.
/// Every call in a hot function can end up with one, and following calls without
/// limit would compile the rest of the function again for each; this keeps the
/// copies small, yet lets a loop that unwound make its calls natively again.
const MAX_RESUMED_CALL_INSTRUCTIONS: usize = 256;
/// Whether Tier-1 `AArch64` code calls other Tier-1 functions natively, with the
/// code after the call in the same unit.
const HAS_NATIVE_GUEST_CALLS: bool = cfg!(target_arch = "x86_64");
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

        for index in 0..block.op_codes.len() {
            ctx.set_curr_op_in_block(&block.op_codes, index);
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

        self.finish(ctx, entry_address, guest_size, high_cq, true)
    }

    /// How many instructions a Tier-1 unit at `entry_address` may decode before it
    /// stops following calls.
    fn call_instruction_budget(
        &self,
        entry_address: u64,
        read: impl Fn(u64) -> Option<u32>,
    ) -> usize {
        let previous = entry_address.wrapping_sub(INSTRUCTION_SIZE);
        let previous_name =
            read(previous).map(|word| self.table.decode(previous, word).inst_name());
        if matches!(previous_name, Some(InstName::Bl | InstName::Blr)) {
            MAX_RESUMED_CALL_INSTRUCTIONS
        } else {
            MAX_BLOCK_INSTRUCTIONS
        }
    }

    /// Whether execution can continue past `block`'s last instruction into the
    /// instruction at its `end_address` without leaving the function: a
    /// conditional branch's not-taken path, the resume after an `SVC`, or a
    /// mid-stream split. The return from a call is not covered.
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
    /// marked, so a branch to a guest address lands on the right block. So does a
    /// `BR` that jumps through a table to one of the cases of a `switch`.
    ///
    /// With `high_cq`, calls (`BL`/`BLR`) to other `high_cq` functions in the
    /// context's fast table run on the host stack, and the code after them is part
    /// of this function. All other calls, and other register-indirect/return
    /// terminators, leave it for the next function or the dispatcher.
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
        let max_call_insns = if high_cq && HAS_NATIVE_GUEST_CALLS {
            self.call_instruction_budget(entry_address, &read)
        } else {
            0
        };
        let blocks = decode_function_across_calls(
            &self.table,
            entry_address,
            max_insns,
            max_call_insns,
            &read,
        );
        if max_call_insns == 0 && blocks.iter().all(|block| block.jump_table.is_none()) {
            return self.translate_blocks(entry_address, high_cq, &blocks);
        }
        // What follows a call that never returns need not be code, and neither need
        // what looks like the cases of a `switch`. If it breaks the compile, do without
        // either, as in the plain decode below, instead of losing the whole function to
        // it.
        let compiled = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            self.translate_blocks(entry_address, high_cq, &blocks)
        }));
        if let Ok(Ok(func)) = compiled {
            return Ok(func);
        }
        let blocks = decode_function(&self.table, entry_address, max_insns, &read);
        self.translate_blocks(entry_address, high_cq, &blocks)
    }

    /// Compile the decoded `blocks` of the function at `entry_address`.
    fn translate_blocks(
        &self,
        entry_address: u64,
        high_cq: bool,
        blocks: &[Block],
    ) -> Result<TranslatedFunction, TranslateError> {
        let (Some(first), Some(last)) = (blocks.first(), blocks.last()) else {
            return Err(TranslateError::EmptyBlock);
        };
        let guest_start = first.address.min(entry_address);
        let guest_size = last.end_address().saturating_sub(guest_start);

        let mut ctx =
            ArmEmitterContext::new(entry_address, high_cq, false, Aarch32Mode::User, false);

        // Block start addresses, for the back-edge test below (C# expresses the
        // same condition as `block.Branch is { Exit: false }` -- the branch
        // target is another block of this function).
        let block_addresses: std::collections::HashSet<u64> =
            blocks.iter().map(|b| b.address).collect();

        for (block_index, block) in blocks.iter().enumerate() {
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
            // A call can be made natively if the next block emitted is the code it
            // returns to.
            ctx.set_call_continues(
                high_cq
                    && HAS_NATIVE_GUEST_CALLS
                    && blocks
                        .get(block_index + 1)
                        .is_some_and(|next| next.address == block.end_address()),
            );
            let op_codes = if try_emit_exclusive_rmw(&mut ctx, block) {
                &[]
            } else {
                block.op_codes.as_slice()
            };
            let is_back_edge = |t: u64| t <= block.address && block_addresses.contains(&t);
            // The cases of a `switch` and the index, once it is used to load the
            // address. The register may hold something else by the time of the `BR`.
            let mut switch = None;
            for (index, op) in op_codes.iter().enumerate() {
                if let Some(jump_table) = &block.jump_table {
                    if jump_table.load_address == block.address + index as u64 * INSTRUCTION_SIZE {
                        let register = ctx.ctx.register(
                            i32::from(jump_table.index_register),
                            RegisterType::Integer,
                            OperandType::I64,
                        );
                        switch = Some((ctx.ctx.copy(register), jump_table.targets.as_slice()));
                    }
                }
                let is_last = index == block.op_codes.len() - 1;
                let cases = match switch {
                    Some((_, cases)) if is_last => cases,
                    _ => &[],
                };
                // A loop back-edge (the block's terminator branching backward to
                // another block of this function) gets a synchronization point
                // before the branch, so a guest spin loop compiled with an
                // internal back-edge stays interruptible instead of never
                // returning to the dispatcher. C# `Translator.cs:415-421`
                // (`block.Branch is { Exit: false } && block.Branch.Address <=
                // block.Address` on the last opcode).
                if is_last
                    && (direct_branch_target(op).is_some_and(is_back_edge)
                        || cases.iter().copied().any(is_back_edge))
                {
                    emit_synchronization(&mut ctx);
                }
                ctx.set_curr_op_in_block(&block.op_codes, index);
                match switch {
                    Some((case_index, _)) if is_last => {
                        emit_br_to_case(&mut ctx, case_index, cases, |t| {
                            block_addresses.contains(&t)
                        });
                    }
                    _ => emit_instruction(&mut ctx)?,
                }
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

        self.finish(ctx, guest_start, guest_size, high_cq, true)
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

        let block_addresses: std::collections::HashSet<u64> =
            blocks.iter().map(|b| b.address).collect();

        for block in &blocks {
            ctx.reset_block_state();
            let label = ctx.get_label(block.address);
            ctx.ctx.mark_label(label, BasicBlockFrequency::Default);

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

        self.finish(ctx, guest_start, guest_size, high_cq, false)
    }

    /// Finalize an emitter context: build the CFG, compile for the host, map the
    /// code into the executable cache, and wrap it as a callable.
    ///
    /// Guest ABI: `fn(*mut NativeContext) -> u64` -- one pointer argument, a u64
    /// next-PC return. `is_a64` tells the code generator the guest is `AArch64`.
    fn finish(
        &self,
        ctx: ArmEmitterContext,
        guest_start: u64,
        guest_size: u64,
        high_cq: bool,
        is_a64: bool,
    ) -> Result<TranslatedFunction, TranslateError> {
        let mut options = CompilerOptions::GUEST_ABI;
        options.set(CompilerOptions::OPTIMIZE, high_cq);
        options.set(CompilerOptions::A64_GUEST, is_a64);
        let cfg = ctx.ctx.into_control_flow_graph();
        let mut cctx = CompilerContext::new(cfg, vec![OperandType::I64], OperandType::I64, options);
        let compiled = compile(&mut cctx, host_architecture())
            .map_err(|e| TranslateError::CodeGen(e.to_string()))?;

        let code_size = u32::try_from(compiled.code().len()).unwrap_or(0);
        let code_ptr = self
            .jit_cache
            .map(&compiled)
            .map_err(|e| TranslateError::CodeGen(e.to_string()))?;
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
    /// The result is a prefix of `items`: it is shorter if the cache has no room
    /// for the rest, which can still be translated on demand.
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
    ///
    /// # Errors
    ///
    /// Returns [`JitCacheError`] if the cache has no room for the code.
    pub unsafe fn load_cached_function(
        &self,
        code: &[u8],
        guest_size: u64,
        high_cq: bool,
    ) -> Result<TranslatedFunction, JitCacheError> {
        let code_size = u32::try_from(code.len()).unwrap_or(0);
        let code_ptr = self.jit_cache.map_bytes(code)?;
        // SAFETY: Caller upholds that `code` is valid host machine code for
        // `GuestFunction`, and `self.jit_cache` keeps `code_ptr` executable.
        let func: GuestFunction =
            unsafe { std::mem::transmute::<*const u8, GuestFunction>(code_ptr) };
        Ok(TranslatedFunction::with_code_size(
            func, code_ptr, code_size, guest_size, high_cq,
        ))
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
        let restored = unsafe { translator_b.load_cached_function(&raw_bytes, 8, true) }
            .expect("map the cached code");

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

    /// `RET` (to X30).
    const RET: u32 = 0xD65F_03C0;

    /// Compile `code`, based at guest address 0, for the given tier.
    fn compile_at_zero(
        translator: &Translator,
        code: &[u32],
        high_cq: bool,
    ) -> crate::translation::TranslatedFunction {
        translator
            .translate_function(0, high_cq, |addr| {
                code.get(usize::try_from(addr / 4).ok()?).copied()
            })
            .expect("translation succeeds")
    }

    #[test]
    fn synchronization_handler_sees_live_registers_and_the_loop_keeps_them() {
        use std::cell::RefCell;
        use std::rc::Rc;

        // Guest registers live in host registers across a loop's synchronization
        // point. The handler (which snapshots them for `svcGetThreadContext3`)
        // must still see their current values, and the loop must carry on with
        // them afterwards:
        //   ADD  X1, X1, #3
        //   SUBS X0, X0, #1
        //   B.NE .-8
        //   RET
        const CODE: [u32; 4] = [0x9100_0C21, 0xF100_0400, 0x54FF_FFC1, RET];

        for high_cq in [false, true] {
            let translator = Translator::new();
            let func = compile_at_zero(&translator, &CODE, high_cq);
            let ctx = NativeContext::new();
            ctx.set_x(0, 5);
            ctx.set_x(30, 0x9000);
            // Two iterations of budget: the third back-edge calls the handler.
            ctx.set_counter(2);

            let seen = Rc::new(RefCell::new(Vec::new()));
            let handler_seen = Rc::clone(&seen);
            let ctx_ptr = std::ptr::from_ref(&ctx);
            crate::instructions::set_synchronization_handler(Box::new(move || {
                // SAFETY: `ctx` outlives the execute call this handler runs in.
                let ctx = unsafe { &*ctx_ptr };
                handler_seen.borrow_mut().push((ctx.get_x(0), ctx.get_x(1)));
            }));
            // SAFETY: matching guest ABI; `ctx` lives for the call.
            let next_pc = unsafe { func.execute(ctx.base_ptr()) };
            crate::instructions::clear_synchronization_handler();

            assert_eq!(*seen.borrow(), [(2, 9)], "high_cq={high_cq}: snapshot");
            assert_eq!(next_pc, 0x9000);
            assert_eq!(ctx.get_x(0), 0);
            assert_eq!(ctx.get_x(1), 15);
        }
    }

    #[test]
    fn counter_read_preserves_live_registers() {
        //   ADD X0, X0, #1
        //   MRS X1, CNTVCT_EL0
        //   ADD X0, X0, #1
        //   RET
        const CODE: [u32; 4] = [0x9100_0400, 0xD53B_E041, 0x9100_0400, RET];
        for high_cq in [false, true] {
            let translator = Translator::new();
            let func = compile_at_zero(&translator, &CODE, high_cq);
            let ctx = NativeContext::new();
            ctx.set_x(0, 40);
            // SAFETY: matching guest ABI; `ctx` lives for the call.
            unsafe { func.execute(ctx.base_ptr()) };
            assert_eq!(ctx.get_x(0), 42, "high_cq={high_cq}");
        }
    }

    #[test]
    fn loop_invariant_fp_in_the_entry_block_honors_guest_rounding() {
        // The entry block is the loop header and the division is loop-invariant,
        // so the optimizer hoists it out of the loop. It must still execute after
        // the guest rounding mode is applied:
        //   FDIV D0, D1, D2
        //   SUBS X0, X0, #1
        //   B.NE .-8
        //   RET
        const CODE: [u32; 4] = [0x1E62_1820, 0xF100_0400, 0x54FF_FFC1, RET];
        const RMODE_MASK: u32 = 0b11 << 22;
        // 1.0 / 3.0 rounded to nearest, up, down, and toward zero.
        const EXPECTED: [u64; 4] = [
            0x3FD5_5555_5555_5555,
            0x3FD5_5555_5555_5556,
            0x3FD5_5555_5555_5555,
            0x3FD5_5555_5555_5555,
        ];

        for high_cq in [false, true] {
            let translator = Translator::new();
            let func = compile_at_zero(&translator, &CODE, high_cq);
            for (rmode, expected) in (0u32..).zip(EXPECTED) {
                let ctx = NativeContext::new();
                ctx.set_fp_state(rmode << 22, RMODE_MASK);
                ctx.set_x(0, 3);
                ctx.set_v(1, crate::state::V128::from_f64(1.0, 0.0));
                ctx.set_v(2, crate::state::V128::from_f64(3.0, 0.0));
                // SAFETY: matching guest ABI; `ctx` lives for the call.
                unsafe { func.execute(ctx.base_ptr()) };
                assert_eq!(
                    ctx.get_v(0).get_u64_e0(),
                    expected,
                    "high_cq={high_cq} rmode={rmode}"
                );
                #[cfg(target_arch = "x86_64")]
                assert_eq!(
                    crate::instructions::arm_fp_mode::host_get_mxcsr() & 0xE040,
                    0,
                    "the host FP mode is restored on exit"
                );
            }
        }
    }

    #[test]
    fn only_fp_arithmetic_brackets_a_block_with_the_guest_fp_mode() {
        use super::{OpCodeTable, decode_single_block};
        use crate::instructions::arm_fp_mode::opcode_uses_host_fp_mode;

        let table = OpCodeTable::new_a64();
        let cases = [
            (0x4EA2_8420, false, "ADD V0.4S, V1.4S, V2.4S"),
            (0x6E22_1C20, false, "EOR V0.16B, V1.16B, V2.16B"),
            (0x4F24_5420, false, "SHL V0.4S, V1.4S, #4"),
            (0x0E20_5820, false, "CNT V0.8B, V1.8B"),
            (0x9E67_0000, false, "FMOV D0, X0"),
            (0x4E22_D420, true, "FADD V0.4S, V1.4S, V2.4S"),
            (0x1E22_1820, true, "FDIV S0, S1, S2"),
            (0x4E21_D820, true, "SCVTF V0.4S, V1.4S"),
            (0x1E22_2020, true, "FCMP S1, S2"),
        ];
        for (word, expected, name) in cases {
            let block = decode_single_block(&table, 0, 1, |_| Some(word));
            assert_eq!(
                opcode_uses_host_fp_mode(&block.op_codes[0]),
                expected,
                "{name}"
            );
        }
    }

    /// Guest FPCR values that change half-precision conversions, plus the default.
    fn half_precision_fpcr_modes() -> [u32; 8] {
        use crate::state::Fpcr;
        [
            0,
            Fpcr::RMODE0.bits(),
            Fpcr::RMODE1.bits(),
            Fpcr::RMODE0.bits() | Fpcr::RMODE1.bits(),
            Fpcr::FZ.bits(),
            Fpcr::DN.bits(),
            Fpcr::AHP.bits(),
            Fpcr::AHP.bits() | Fpcr::DN.bits() | Fpcr::FZ.bits(),
        ]
    }

    /// A `SoftFloat` evaluation context in the given FPCR mode.
    fn soft_float_context(fpcr: u32) -> crate::state::ExecutionContext {
        let mut soft = crate::state::ExecutionContext::new();
        soft.fpcr = crate::state::Fpcr::from_bits_retain(fpcr);
        soft
    }

    #[test]
    fn fcvtl_matches_soft_float_for_every_half() {
        use crate::instructions::soft_float::fp16_to_fp32;
        use crate::state::{Fpsr, V128};

        //   FCVTL  V0.4S, V1.4H
        //   FCVTL2 V2.4S, V1.8H
        //   RET
        const CODE: [u32; 3] = [0x0E21_7820, 0x4E21_7822, RET];
        let translator = Translator::new();
        let func = compile_at_zero(&translator, &CODE, true);
        let ctx = NativeContext::new();

        for fpcr in half_precision_fpcr_modes() {
            for first in (0u16..=u16::MAX).step_by(8) {
                let halves: [u16; 8] = std::array::from_fn(|i| first + i as u16);
                let mut source = V128::ZERO;
                for (i, &half) in halves.iter().enumerate() {
                    source.insert_u16(i, half);
                }
                ctx.set_fp_state(fpcr, u32::MAX);
                ctx.set_v(1, source);
                // SAFETY: matching guest ABI; `ctx` lives for the call.
                unsafe { func.execute(ctx.base_ptr()) };

                let mut soft = soft_float_context(fpcr);
                for (i, &half) in halves.iter().enumerate() {
                    let expected = fp16_to_fp32(half, &mut soft).to_bits();
                    let actual = ctx.get_v(if i < 4 { 0 } else { 2 }).extract_u32(i % 4);
                    assert_eq!(actual, expected, "half={half:#06x} fpcr={fpcr:#x}");
                }
                assert_eq!(
                    ctx.get_fp_state(Fpsr::MASK.bits()),
                    soft.fpsr.bits(),
                    "FPSR for halves {first:#06x}.. fpcr={fpcr:#x}"
                );
            }
        }
    }

    #[test]
    fn fcvtn_and_scalar_fcvt_match_soft_float() {
        use crate::instructions::soft_float::fp32_to_fp16;
        use crate::state::{Fpsr, V128};

        //   FCVTN  V0.4H, V1.4S
        //   FCVTN2 V2.8H, V1.4S
        //   FCVT   H3, S1
        //   RET
        const CODE: [u32; 4] = [0x0E21_6820, 0x4E21_6822, 0x1E23_C023, RET];
        // Signed zeros, exact values, both overflow boundaries, infinities, quiet
        // and signaling NaNs, the normal/subnormal boundary, ties, and singles
        // too small for a half.
        const SINGLES: [u32; 28] = [
            0x0000_0000,
            0x8000_0000,
            0x3F80_0000,
            0xC2F6_E979,
            0x477F_E000,
            0x477F_EFFF,
            0x477F_F000,
            0xC780_0000,
            0x7F7F_FFFF,
            0x7F80_0000,
            0xFF80_0000,
            0x7FC0_1234,
            0x7F80_0001,
            0xFFBF_FFFF,
            0x3880_0000,
            0x387F_FFFF,
            0x387F_C000,
            0xB87F_E000,
            0x3300_0000,
            0x3300_0001,
            0x3380_0000,
            0x33C0_0000,
            0x3280_0000,
            0x0000_0001,
            0x8040_0000,
            0x3F80_1000,
            0x3F80_3000,
            0x3F80_1001,
        ];

        let translator = Translator::new();
        let func = compile_at_zero(&translator, &CODE, true);
        let ctx = NativeContext::new();
        let kept = 0x0123_4567_89AB_CDEF;

        for fpcr in half_precision_fpcr_modes() {
            for singles in SINGLES.chunks_exact(4) {
                ctx.set_fp_state(fpcr, u32::MAX);
                ctx.set_v(
                    1,
                    V128::from_u32(singles[0], singles[1], singles[2], singles[3]),
                );
                ctx.set_v(2, V128::from_u64(kept, u64::MAX));
                // SAFETY: matching guest ABI; `ctx` lives for the call.
                unsafe { func.execute(ctx.base_ptr()) };

                let mut soft = soft_float_context(fpcr);
                let mut halves = 0u64;
                for (i, &single) in singles.iter().enumerate() {
                    let half = fp32_to_fp16(f32::from_bits(single), &mut soft);
                    halves |= u64::from(half) << (16 * i);
                }
                let context = format!("singles={singles:08x?} fpcr={fpcr:#x}");
                assert_eq!(ctx.get_v(0), V128::from_u64(halves, 0), "{context}");
                assert_eq!(ctx.get_v(2), V128::from_u64(kept, halves), "{context}");
                assert_eq!(
                    ctx.get_v(3),
                    V128::from_u64(halves & 0xFFFF, 0),
                    "{context}"
                );
                assert_eq!(
                    ctx.get_fp_state(Fpsr::MASK.bits()),
                    soft.fpsr.bits(),
                    "FPSR for {context}"
                );
            }
        }
    }

    #[test]
    fn whole_register_structure_transfers_place_every_element() {
        use crate::state::V128;

        // `(opcode, registers, structure elements)` of LD1 x1..x4 and LD2.
        const FORMS: [(u32, usize, usize); 5] = [
            (0b0111, 1, 1),
            (0b1010, 2, 1),
            (0b0110, 3, 1),
            (0b0010, 4, 1),
            (0b1000, 2, 2),
        ];
        const COPY_AT: usize = 64;
        const UNTOUCHED: u8 = 0xEE;

        for (opcode, registers, structure) in FORMS {
            for (q, register_bytes) in [(0u32, 8usize), (1, 16)] {
                for size in 0u32..4 {
                    if q == 0 && size == 3 && structure == 2 {
                        continue; // reserved encoding
                    }
                    // LDn {V30..}, [X0], #imm ; STn {V30..}, [X1], #imm ; RET
                    // The register list wraps from V31 to V0.
                    let common = (q << 30) | (opcode << 12) | (size << 10) | 0x1E;
                    let code = [0x0CDF_0000 | common, 0x0C9F_0020 | common, RET];

                    let mut memory = vec![UNTOUCHED; 2 * COPY_AT];
                    for (i, byte) in (0u8..).zip(&mut memory[..COPY_AT]) {
                        *byte = i.wrapping_mul(7).wrapping_add(0x10);
                    }
                    let translator = Translator::new();
                    let func = compile_at_zero(&translator, &code, true);
                    let ctx = NativeContext::new();
                    ctx.set_memory_base(memory.as_mut_ptr() as u64);
                    ctx.set_x(1, COPY_AT as u64);
                    for r in 0..32 {
                        ctx.set_v(r, V128::from_u64(u64::MAX, u64::MAX));
                    }
                    // SAFETY: matching guest ABI; `ctx` and `memory` live for the
                    // call, and every access stays inside `memory`.
                    unsafe { func.execute(ctx.base_ptr()) };

                    let name = format!("opcode={opcode:#06b} q={q} size={size}");
                    let element_bytes = 1usize << size;
                    let total = registers * register_bytes;
                    for r in 0..registers {
                        let mut expected = [0u8; 16];
                        for (i, byte) in expected[..register_bytes].iter_mut().enumerate() {
                            let (element, offset) = (i / element_bytes, i % element_bytes);
                            let index = if structure == 1 {
                                r * register_bytes + i
                            } else {
                                (element * structure + r) * element_bytes + offset
                            };
                            *byte = memory[index];
                        }
                        assert_eq!(ctx.get_v((30 + r) % 32).to_bytes(), expected, "{name} r{r}");
                    }
                    assert_eq!(
                        memory[COPY_AT..COPY_AT + total],
                        memory[..total],
                        "{name}: storing the registers back reproduces the bytes"
                    );
                    assert!(
                        memory[COPY_AT + total..].iter().all(|&b| b == UNTOUCHED),
                        "{name}: nothing past the transfer is written"
                    );
                    assert_eq!(ctx.get_x(0), total as u64, "{name}: load writeback");
                    assert_eq!(
                        ctx.get_x(1),
                        (COPY_AT + total) as u64,
                        "{name}: store writeback"
                    );
                }
            }
        }
    }

    // The unfused reference is deliberate: hosts without FMA round twice.
    #[allow(clippy::suboptimal_flops)]
    #[test]
    fn fused_multiply_add_family_rounds_once() {
        use crate::state::V128;

        const CODE: [u32; 7] = [
            0x1F02_0C20, // FMADD  S0, S1, S2, S3
            0x1F02_8C25, // FMSUB  S5, S1, S2, S3
            0x1F22_0C26, // FNMADD S6, S1, S2, S3
            0x1F22_8C27, // FNMSUB S7, S1, S2, S3
            0x4E22_CC24, // FMLA   V4.4S, V1.4S, V2.4S
            0x4EA2_CC30, // FMLS   V16.4S, V1.4S, V2.4S
            RET,
        ];
        #[cfg(target_arch = "x86_64")]
        let fused = std::arch::is_x86_feature_detected!("avx")
            && std::arch::is_x86_feature_detected!("fma");
        #[cfg(not(target_arch = "x86_64"))]
        let fused = true;
        let mul_add = |n: f32, m: f32, a: f32| if fused { n.mul_add(m, a) } else { a + n * m };

        // n * m = 1 + 2^-11 + 2^-24 needs one bit more than a single holds, so
        // canceling its leading bits exposes whether the product was rounded.
        let n = f32::from_bits(0x3F80_0800);
        let m = n;
        let translator = Translator::new();
        for high_cq in [false, true] {
            let func = compile_at_zero(&translator, &CODE, high_cq);
            for a in [f32::from_bits(0x3F80_1000), f32::from_bits(0xBF80_1000)] {
                let ctx = NativeContext::new();
                ctx.set_v(1, V128::from_f32(n, n, n, n));
                ctx.set_v(2, V128::from_f32(m, m, m, m));
                ctx.set_v(3, V128::from_f32(a, 9.0, 9.0, 9.0));
                ctx.set_v(4, V128::from_f32(a, a, a, a));
                ctx.set_v(16, V128::from_f32(a, a, a, a));
                // SAFETY: matching guest ABI; `ctx` lives for the call.
                unsafe { func.execute(ctx.base_ptr()) };

                let scalar = |value: f32| V128::from_f32(value, 0.0, 0.0, 0.0);
                let vector = |value: f32| V128::from_f32(value, value, value, value);
                let name = format!("high_cq={high_cq} a={a}");
                assert_eq!(ctx.get_v(0), scalar(mul_add(n, m, a)), "FMADD {name}");
                assert_eq!(ctx.get_v(5), scalar(mul_add(-n, m, a)), "FMSUB {name}");
                assert_eq!(ctx.get_v(6), scalar(mul_add(-n, m, -a)), "FNMADD {name}");
                assert_eq!(ctx.get_v(7), scalar(mul_add(n, m, -a)), "FNMSUB {name}");
                assert_eq!(ctx.get_v(4), vector(mul_add(n, m, a)), "FMLA {name}");
                assert_eq!(ctx.get_v(16), vector(mul_add(-n, m, a)), "FMLS {name}");
            }
        }
    }

    /// Opcode byte and rounding-mode immediate of every register-to-register
    /// `ROUNDSS` (`0A`) and `ROUNDSD` (`0B`) in `code`, in the legacy
    /// (`66 [REX] 0F 3A`) or the AVX encoding.
    #[cfg(target_arch = "x86_64")]
    fn scalar_rounds(code: &[u8]) -> Vec<(u8, u8)> {
        let mut rounds = Vec::new();
        for start in 0..code.len() {
            let (opcode, operands) = match &code[start..] {
                [0x66, 0x0F, 0x3A, opcode @ (0x0A | 0x0B), operands @ ..]
                | [
                    0x66,
                    0x40..=0x4F,
                    0x0F,
                    0x3A,
                    opcode @ (0x0A | 0x0B),
                    operands @ ..,
                ] => (*opcode, operands),
                // Three-byte VEX with opcode map `0F 3A` and the `66` prefix.
                [0xC4, map, prefix, opcode @ (0x0A | 0x0B), operands @ ..]
                    if map & 0x1F == 3 && prefix & 3 == 1 =>
                {
                    (*opcode, operands)
                }
                _ => continue,
            };
            if let [0xC0..=0xFF, immediate, ..] = operands {
                rounds.push((opcode, immediate & 0b11));
            }
        }
        rounds
    }

    #[test]
    fn frint_is_native_and_exact_at_the_edges() {
        use crate::state::V128;

        const DOUBLE: u32 = 1 << 22;
        // Each with the immediate that `ROUNDSS`/`ROUNDSD` takes for it.
        const INSTRUCTIONS: [(&str, u32, u8); 3] = [
            ("FRINTN", 0x1E24_4020, 0),
            ("FRINTM", 0x1E25_4020, 1),
            ("FRINTP", 0x1E24_C020, 2),
        ];
        // Input, then the result of each of the above.
        const CASES: [(f32, [f32; 3]); 18] = [
            (0.0, [0.0, 0.0, 0.0]),
            (-0.0, [-0.0, -0.0, -0.0]),
            // A fraction that rounds to zero keeps its sign.
            (0.25, [0.0, 0.0, 1.0]),
            (-0.25, [-0.0, -1.0, -0.0]),
            (1.0e-45, [0.0, 0.0, 1.0]),
            (-1.0e-45, [-0.0, -1.0, -0.0]),
            // Ties go to even.
            (0.5, [0.0, 0.0, 1.0]),
            (-0.5, [-0.0, -1.0, -0.0]),
            (1.5, [2.0, 1.0, 2.0]),
            (-1.5, [-2.0, -2.0, -1.0]),
            (2.5, [2.0, 2.0, 3.0]),
            (-2.5, [-2.0, -3.0, -2.0]),
            // Just off a tie.
            (0.499_999_97, [0.0, 0.0, 1.0]),
            (0.500_000_06, [1.0, 0.0, 1.0]),
            // The largest single with a fraction, and one that cannot have any.
            (8_388_607.5, [8_388_608.0, 8_388_607.0, 8_388_608.0]),
            (-1.0e30, [-1.0e30, -1.0e30, -1.0e30]),
            (f32::INFINITY, [f32::INFINITY; 3]),
            (f32::NEG_INFINITY, [f32::NEG_INFINITY; 3]),
        ];
        // A NaN keeps its sign and payload, and a signaling one becomes quiet.
        const SINGLE_NANS: [(u32, u32); 2] =
            [(0x7FC0_1234, 0x7FC0_1234), (0xFFA0_0001, 0xFFE0_0001)];
        const DOUBLE_NANS: [(u64, u64); 2] = [
            (0x7FF8_0000_0000_1234, 0x7FF8_0000_0000_1234),
            (0xFFF4_0000_0000_0001, 0xFFFC_0000_0000_0001),
        ];

        let translator = Translator::new();
        for (column, (name, word, immediate)) in INSTRUCTIONS.into_iter().enumerate() {
            let single = CASES.iter().map(|&(input, results)| {
                (
                    u64::from(input.to_bits()),
                    u64::from(results[column].to_bits()),
                )
            });
            let single_nans = SINGLE_NANS.map(|(input, result)| (input.into(), result.into()));
            let double = CASES.iter().map(|&(input, results)| {
                (
                    f64::from(input).to_bits(),
                    f64::from(results[column]).to_bits(),
                )
            });
            let forms = [
                (word, 0x0A, single.chain(single_nans).collect::<Vec<_>>()),
                (word | DOUBLE, 0x0B, double.chain(DOUBLE_NANS).collect()),
            ];
            for (word, opcode, cases) in forms {
                for high_cq in [false, true] {
                    let func = compile_at_zero(&translator, &[word, RET], high_cq);
                    #[cfg(target_arch = "x86_64")]
                    if std::arch::is_x86_feature_detected!("sse4.1") {
                        assert_eq!(
                            scalar_rounds(func.code_bytes()),
                            [(opcode, immediate)],
                            "{name} {word:#010x} high_cq={high_cq}"
                        );
                    }
                    #[cfg(not(target_arch = "x86_64"))]
                    let _ = (opcode, immediate);

                    // The FPCR rounding mode has no say in these.
                    for rmode in 0u32..4 {
                        for &(input, expected) in &cases {
                            let ctx = NativeContext::new();
                            ctx.set_fp_state(rmode << 22, 0b11 << 22);
                            ctx.set_v(1, V128::from_u64(input, u64::MAX));
                            // SAFETY: matching guest ABI; `ctx` lives for the call.
                            unsafe { func.execute(ctx.base_ptr()) };
                            assert_eq!(
                                ctx.get_v(0),
                                V128::from_u64(expected, 0),
                                "{name} {word:#010x} of {input:#x} high_cq={high_cq} rmode={rmode}"
                            );
                        }
                    }
                }
            }
        }
    }

    // Saturating like `as`, with NaN converted to zero, is what `FCVT*` does.
    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
    #[test]
    fn fcvt_to_a_general_register_rounds_as_its_opcode_says() {
        use crate::state::V128;

        const UNSIGNED: u32 = 1 << 16;
        const DOUBLE: u32 = 1 << 22;
        const TO_X: u32 = 1 << 31;
        type Rounding = (&'static str, u32, fn(f64) -> f64, Option<u8>);
        // Each with the immediate that `ROUNDSS`/`ROUNDSD` takes for it, where one
        // instruction does the rounding. x86 cannot round ties away from zero.
        const ROUNDINGS: [Rounding; 5] = [
            ("FCVTN", 0x1E20_0020, f64::round_ties_even, Some(0)),
            ("FCVTP", 0x1E28_0020, f64::ceil, Some(2)),
            ("FCVTM", 0x1E30_0020, f64::floor, Some(1)),
            ("FCVTZ", 0x1E38_0020, f64::trunc, Some(3)),
            ("FCVTA", 0x1E24_0020, f64::round, None),
        ];
        const INPUTS: [f64; 28] = [
            0.0,
            -0.0,
            0.25,
            -0.25,
            0.5,
            -0.5,
            0.75,
            -0.75,
            1.5,
            -1.5,
            2.5,
            -2.5,
            0.499_999_970_197_677_6, // the largest single below 0.5
            -0.499_999_970_197_677_6,
            8_388_607.5,
            -8_388_607.5,
            2_147_483_646.5, // around the limits of each integer type
            2_147_483_647.5,
            -2_147_483_648.5,
            4_294_967_295.5,
            9.3e18,
            -9.3e18,
            1.9e19,
            1.0e30,
            -1.0e30,
            f64::INFINITY,
            f64::NEG_INFINITY,
            f64::NAN,
        ];

        let translator = Translator::new();
        for (name, base, round, immediate) in ROUNDINGS {
            for form in 0u32..8 {
                let [unsigned, double, to_x] = [1, 2, 4].map(|bit| form & bit != 0);
                let word = base
                    | if unsigned { UNSIGNED } else { 0 }
                    | if double { DOUBLE } else { 0 }
                    | if to_x { TO_X } else { 0 };
                for high_cq in [false, true] {
                    let func = compile_at_zero(&translator, &[word, RET], high_cq);
                    #[cfg(target_arch = "x86_64")]
                    if std::arch::is_x86_feature_detected!("sse4.1") {
                        if let Some(immediate) = immediate {
                            assert_eq!(
                                scalar_rounds(func.code_bytes()),
                                [(if double { 0x0B } else { 0x0A }, immediate)],
                                "{name} {word:#010x} high_cq={high_cq}"
                            );
                        }
                    }
                    #[cfg(not(target_arch = "x86_64"))]
                    let _ = immediate;

                    for input in INPUTS {
                        let (value, bits) = if double {
                            (input, input.to_bits())
                        } else {
                            let single = input as f32;
                            (f64::from(single), u64::from(single.to_bits()))
                        };
                        let rounded = round(value);
                        let expected = match (unsigned, to_x) {
                            (false, false) => u64::from(rounded as i32 as u32),
                            (false, true) => rounded as i64 as u64,
                            (true, false) => u64::from(rounded as u32),
                            (true, true) => rounded as u64,
                        };
                        let ctx = NativeContext::new();
                        ctx.set_v(1, V128::from_u64(bits, u64::MAX));
                        // SAFETY: matching guest ABI; `ctx` lives for the call.
                        unsafe { func.execute(ctx.base_ptr()) };
                        assert_eq!(
                            ctx.get_x(0),
                            expected,
                            "{name} {word:#010x} of {value} high_cq={high_cq}"
                        );
                    }
                }
            }
        }
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn tail_chain_enters_only_aligned_in_range_tier1_targets() {
        // Caller at 0x1000: ADD X0, X0, #1 ; RET
        const CALLER: [u32; 2] = [0x9100_0400, RET];
        // Callee at 0x2000: ADD X0, X0, #16 ; MOVZ X30, #0x3000 ; RET
        const CALLEE: [u32; 3] = [0x9100_4000, 0xD286_001E, RET];
        const TABLE_BASE: u64 = 0x1000;
        const CALLEE_SLOT: usize = (0x2000 - 0x1000) / 4;

        let translator = Translator::new();
        let caller = translator
            .translate_function(0x1000, true, reader(0x1000, &CALLER))
            .expect("translate caller");
        let callee = translator
            .translate_function(0x2000, true, reader(0x2000, &CALLEE))
            .expect("translate callee");
        // Bit 0 tags a Tier-1 entry. 0x3000 lies past the end of the table.
        let mut table = vec![0u64; CALLEE_SLOT + 1];
        table[CALLEE_SLOT] = callee.func_pointer() as u64 | 1;

        for (target, expected_pc, expected_x0) in [
            (0x2000, 0x3000, 17), // chains, then the callee's return falls back
            (0x2001, 0x2001, 1),
            (0x2002, 0x2002, 1),
            (0x1FFC, 0x1FFC, 1), // empty slot
            (0x0FFC, 0x0FFC, 1), // below the table
        ] {
            let ctx = NativeContext::new();
            ctx.set_fast_table(table.as_ptr() as u64, TABLE_BASE, table.len() as u64);
            ctx.set_x(30, target);
            // SAFETY: matching guest ABI; `ctx`, the table, and both functions
            // live for the call.
            let next_pc = unsafe { caller.execute(ctx.base_ptr()) };
            assert_eq!(next_pc, expected_pc, "target {target:#x}");
            assert_eq!(ctx.get_x(0), expected_x0, "target {target:#x}");
        }
    }

    #[test]
    fn byte_vector_operations_match_a_scalar_model() {
        use crate::state::V128;

        const CODE: [u32; 13] = [
            0x4E20_5802, // CNT   V2.16B, V0.16B
            0x6E60_5803, // RBIT  V3.16B, V0.16B
            0x4F0B_5404, // SHL   V4.16B, V0.16B, #3
            0x4E21_8C05, // CMTST V5.16B, V0.16B, V1.16B
            0x0E20_5806, // CNT   V6.8B, V0.8B
            0x2E60_5807, // RBIT  V7.8B, V0.8B
            0x0F0F_5408, // SHL   V8.8B, V0.8B, #7
            0x0E21_8C09, // CMTST V9.8B, V0.8B, V1.8B
            0x4E61_8C0A, // CMTST V10.8H, V0.8H, V1.8H
            0x4EA1_8C0B, // CMTST V11.4S, V0.4S, V1.4S
            0x4EE1_8C0C, // CMTST V12.2D, V0.2D, V1.2D
            0x5EE1_8C0D, // CMTST D13, D0, D1
            RET,
        ];
        let translator = Translator::new();
        let func = compile_at_zero(&translator, &CODE, true);

        let low_half = |full: [u8; 16]| {
            let mut half = [0u8; 16];
            half[..8].copy_from_slice(&full[..8]);
            half
        };
        // The rows cover every byte value.
        for row in 0..16u8 {
            let n: [u8; 16] = std::array::from_fn(|i| row * 16 + i as u8);
            // Only one byte has bits in common with `n` (none do in row 0).
            let m: [u8; 16] =
                std::array::from_fn(|i| if i == usize::from(row) { n[i] } else { !n[i] });
            let test_bits = |element_size: usize| {
                let mut result = [0u8; 16];
                for start in (0..16).step_by(element_size) {
                    let element = start..start + element_size;
                    if element.clone().any(|i| n[i] & m[i] != 0) {
                        result[element].fill(0xFF);
                    }
                }
                result
            };
            let popcount = n.map(|byte| byte.count_ones() as u8);
            let reversed = n.map(u8::reverse_bits);

            let ctx = NativeContext::new();
            ctx.set_v(0, V128::from_bytes(&n));
            ctx.set_v(1, V128::from_bytes(&m));
            for i in 2..14 {
                ctx.set_v(i, V128::from_u64(u64::MAX, u64::MAX));
            }
            // SAFETY: matching guest ABI; `ctx` lives for the call.
            unsafe { func.execute(ctx.base_ptr()) };

            for (register, expected, name) in [
                (2, popcount, "CNT.16B"),
                (3, reversed, "RBIT.16B"),
                (4, n.map(|byte| byte << 3), "SHL.16B"),
                (5, test_bits(1), "CMTST.16B"),
                (6, low_half(popcount), "CNT.8B"),
                (7, low_half(reversed), "RBIT.8B"),
                (8, low_half(n.map(|byte| byte << 7)), "SHL.8B"),
                (9, low_half(test_bits(1)), "CMTST.8B"),
                (10, test_bits(2), "CMTST.8H"),
                (11, test_bits(4), "CMTST.4S"),
                (12, test_bits(8), "CMTST.2D"),
                (13, low_half(test_bits(8)), "CMTST D"),
            ] {
                assert_eq!(ctx.get_v(register).to_bytes(), expected, "{name} row {row}");
            }
        }
    }

    /// Guest calls made on the host stack.
    #[cfg(target_arch = "x86_64")]
    /// `switch` statements that jump through a table.
    mod jump_tables {
        use super::{RET, Translator};
        use crate::state::NativeContext;
        use crate::translation::TranslatedFunction;

        /// Guest address of the first instruction.
        const BASE: u64 = 0x1000;
        /// Guest address that the function returns to.
        const END: u64 = 0xF000_0000;
        const TIERS: [bool; 2] = [false, true];

        const CASES: u64 = 16;
        const LOOP: u64 = BASE + 0x04;
        const FIRST_CASE: u64 = BASE + 0x20;
        const TABLE: u64 = BASE + 0xF4;

        const fn case_address(case: u64) -> u64 {
            FIRST_CASE + case * 12
        }

        /// A loop that runs X2 times, each time taking the next 5 bits of X1 for a
        /// `switch`. Case `i` of 16 sets X0 to `5 * X0 + i + 1`, and the default to
        /// `5 * X0 + 100`.
        fn switch_loop() -> Vec<u32> {
            const MULTIPLY_BY_5: u32 = 0x8B00_0800; // ADD X0, X0, X0, LSL #2
            let mut code = vec![
                0x1000_07A9, // ADR   X9, TABLE
                0x1200_1028, // AND   W8, W1, #0x1F
                0xD345_FC21, // LSR   X1, X1, #5
                0x7100_3D1F, // CMP   W8, #15
                0x5400_0688, // B.HI  default
                0xB8A8_792B, // LDRSW X11, [X9, X8, LSL #2]
                0x8B0B_012B, // ADD   X11, X9, X11
                0xD61F_0160, // BR    X11
            ];
            for case in 0..CASES as u32 {
                let to_next = (0xE8 - 0x28) / 4 - 3 * case;
                let add = 0x9100_0000 | ((case + 1) << 10); // ADD X0, X0, #case + 1
                code.extend([MULTIPLY_BY_5, add, 0x1400_0000 | to_next]);
            }
            code.extend([
                // default:
                MULTIPLY_BY_5,
                0x9101_9000, // ADD  X0, X0, #100
                // next:
                0xF100_0442, // SUBS X2, X2, #1
                0x54FF_F8C1, // B.NE LOOP
                RET,
            ]);
            assert_eq!(code.len() as u64 * 4, TABLE - BASE);
            code.extend((0..CASES).map(|case| table_entry(case_address(case))));
            code
        }

        /// The table entry that leads to `target`.
        const fn table_entry(target: u64) -> u32 {
            target.wrapping_sub(TABLE) as u32
        }

        /// What [`switch_loop`] computes for the given indices.
        fn expected(indices: &[u64]) -> u64 {
            indices.iter().fold(1, |x0: u64, &index| {
                let addend = if index < CASES { index + 1 } else { 100 };
                x0.wrapping_mul(5).wrapping_add(addend)
            })
        }

        fn translate(
            translator: &Translator,
            pc: u64,
            high_cq: bool,
            memory: &[u32],
        ) -> TranslatedFunction {
            translator
                .translate_function(pc, high_cq, |addr| {
                    let index = usize::try_from(addr.checked_sub(BASE)? / 4).ok()?;
                    memory.get(index).copied()
                })
                .expect("translation succeeds")
        }

        /// A context about to run [`switch_loop`] in `memory` for the given indices.
        fn context(memory: &[u32], indices: &[u64]) -> NativeContext {
            let ctx = NativeContext::new();
            ctx.set_memory_base((memory.as_ptr() as u64).wrapping_sub(BASE));
            let packed = indices
                .iter()
                .rev()
                .fold(0, |bits, index| bits << 5 | index);
            ctx.set_x(0, 1);
            ctx.set_x(1, packed);
            ctx.set_x(2, indices.len() as u64);
            ctx.set_x(30, END);
            ctx
        }

        #[test]
        fn a_sixteen_case_loop_is_one_unit_entered_once() {
            let memory = switch_loop();
            let mut sequences: Vec<Vec<u64>> = (0..32).map(|index| vec![index]).collect();
            sequences.extend((0..32).map(|i| (0..12).map(|j| (i * 7 + j * 11) % 32).collect()));
            sequences.push(vec![15; 12]);
            let translator = Translator::new();
            for high_cq in TIERS {
                let func = translate(&translator, BASE, high_cq, &memory);
                assert_eq!(func.guest_size(), TABLE - BASE, "all cases are included");
                for indices in &sequences {
                    let ctx = context(&memory, indices);
                    // SAFETY: matching guest ABI; `ctx` and `memory` are live.
                    let next_pc = unsafe { func.execute(ctx.base_ptr()) };
                    assert_eq!(next_pc, END, "never leaves the unit: {indices:?}");
                    assert_eq!(ctx.get_x(0), expected(indices), "{indices:?}");
                    assert_eq!(ctx.get_x(2), 0);
                    let last = indices[indices.len() - 1];
                    assert_eq!(ctx.get_x(8), last);
                    if let Some(&case) = indices.iter().rev().find(|&&index| index < CASES) {
                        assert_eq!(ctx.get_x(11), case_address(case));
                    }
                }
            }
        }

        /// The jump goes where the table says when it runs, not where it said when the
        /// code was compiled.
        #[test]
        fn a_table_that_changes_is_obeyed() {
            let mut memory = switch_loop();
            let translator = Translator::new();
            let funcs = TIERS.map(|tier| translate(&translator, BASE, tier, &memory));
            let entries = (TABLE - BASE) as usize / 4;
            memory.swap(entries + 3, entries + 5);
            memory[entries + 7] = table_entry(0x8_0000);
            for func in &funcs {
                for (index, target) in [
                    (3, case_address(5)),
                    (5, case_address(3)),
                    (7, 0x8_0000),
                    (4, END),
                    (31, END),
                ] {
                    let ctx = context(&memory, &[2, index]);
                    // SAFETY: matching guest ABI; `ctx` and `memory` are live.
                    let next_pc = unsafe { func.execute(ctx.base_ptr()) };
                    assert_eq!(next_pc, target, "index {index}");
                    let done: &[u64] = if target == END { &[2, index] } else { &[2] };
                    assert_eq!(ctx.get_x(0), expected(done), "index {index}");
                    assert_eq!(ctx.get_x(8), index);
                    assert_eq!(ctx.get_x(2), 2 - done.len() as u64);
                }
            }
        }

        #[test]
        fn a_loop_closed_only_by_a_table_can_be_stopped() {
            let memory = [
                0x1000_0109, // 0x1000: ADR   X9, 0x1020
                0x7100_051F, // 0x1004: CMP   W8, #1
                0x5400_00A8, // 0x1008: B.HI  0x101C
                0xB8A8_792B, // 0x100C: LDRSW X11, [X9, X8, LSL #2]
                0x8B0B_012B, // 0x1010: ADD   X11, X9, X11
                0xD61F_0160, // 0x1014: BR    X11
                RET,
                RET,                            // 0x101C
                0x1004u32.wrapping_sub(0x1020), // 0x1020: the loop
                0x1018u32.wrapping_sub(0x1020),
            ];
            let translator = Translator::new();
            for high_cq in TIERS {
                let func = translate(&translator, BASE, high_cq, &memory);
                let ctx = context(&memory, &[]);
                for (index, stopped, target) in [(1, false, END), (2, false, END), (0, true, 0)] {
                    ctx.set_x(8, index);
                    if stopped {
                        ctx.stop_running();
                    }
                    // SAFETY: matching guest ABI; `ctx` and `memory` are live.
                    let next_pc = unsafe { func.execute(ctx.base_ptr()) };
                    assert_eq!(next_pc, target);
                }
            }
        }

        /// If the code does not fit into one unit, each case is one of its own, and the
        /// cases do not include each other.
        #[test]
        fn a_switch_too_large_for_a_unit_is_left_to_the_dispatcher() {
            let mut memory = switch_loop();
            let filler = (TABLE - BASE) as usize / 4 + CASES as usize;
            // Case 9 continues in a place with more code than fits.
            memory[(case_address(9) + 8 - BASE) as usize / 4] =
                0x1400_0000 | (filler as u32 - (case_address(9) + 8 - BASE) as u32 / 4);
            memory.resize(filler + super::super::MAX_BLOCK_INSTRUCTIONS, 0xD503_201F); // NOP
            memory.push(RET);
            let translator = Translator::new();
            for high_cq in TIERS {
                let func = translate(&translator, BASE, high_cq, &memory);
                let ctx = context(&memory, &[20, 6, 1]);
                // SAFETY: matching guest ABI; `ctx` and `memory` are live.
                let next_pc = unsafe { func.execute(ctx.base_ptr()) };
                assert_eq!(next_pc, case_address(6));
                assert_eq!(ctx.get_x(0), expected(&[20]));

                let func = translate(&translator, next_pc, high_cq, &memory);
                // SAFETY: as above.
                let next_pc = unsafe { func.execute(ctx.base_ptr()) };
                assert_eq!(next_pc, case_address(1));
                assert_eq!(ctx.get_x(0), expected(&[20, 6]));
            }
        }

        /// A case may even be in the middle of the code that computes the address.
        #[test]
        fn a_case_that_splits_the_jump_is_exact() {
            let mut memory = switch_loop();
            const ADD: u64 = LOOP + 0x14; // ADD X11, X9, X11
            memory[(TABLE - BASE) as usize / 4 + 15] = table_entry(ADD);
            let translator = Translator::new();
            for high_cq in TIERS {
                for (index, last_target) in [(4, END), (15, ADD.wrapping_add(TABLE))] {
                    let ctx = context(&memory, &[index]);
                    let mut pc = BASE;
                    for _ in 0..4 {
                        if pc == last_target {
                            break;
                        }
                        let func = translate(&translator, pc, high_cq, &memory);
                        // SAFETY: matching guest ABI; `ctx` and `memory` are live.
                        pc = unsafe { func.execute(ctx.base_ptr()) };
                    }
                    assert_eq!(pc, last_target, "index {index}");
                }
            }
        }
    }

    mod native_calls {
        use std::collections::BTreeMap;

        use super::{RET, Translator};
        use crate::state::{NativeContext, V128};
        use crate::translation::TranslatedFunction;

        /// Guest address of a program's first instruction.
        const BASE: u64 = 0x1000;
        /// Guest address a program's outermost function returns to.
        const END: u64 = 0xF000_0000;

        const SAVE_LR_X19: u32 = 0xAA1E_03F3; // MOV X19, X30
        const LOAD_LR_X19: u32 = 0xAA13_03FE; // MOV X30, X19
        const SAVE_LR_X20: u32 = 0xAA1E_03F4; // MOV X20, X30
        const LOAD_LR_X20: u32 = 0xAA14_03FE; // MOV X30, X20

        /// `ADD X0, X0, #imm`.
        const fn add_x0(imm: u32) -> u32 {
            0x9100_0000 | (imm << 10)
        }

        /// `BL` at `from` to `to`.
        const fn bl(from: u64, to: u64) -> u32 {
            0x9400_0000 | ((to.wrapping_sub(from) >> 2) as u32 & 0x03FF_FFFF)
        }

        /// A guest program with a stand-in for the executor's dispatch loop.
        struct Program {
            translator: Translator,
            code: Vec<u32>,
            functions: BTreeMap<u64, TranslatedFunction>,
            table: Vec<u64>,
        }

        impl Program {
            /// Compile `code`, placed at [`BASE`]. Only the functions at `entries`
            /// go into the fast table, where compiled code can find them.
            fn new(code: &[u32], entries: &[u64]) -> Self {
                let mut program = Self {
                    translator: Translator::new(),
                    code: code.to_vec(),
                    functions: BTreeMap::new(),
                    table: vec![0; code.len()],
                };
                for &entry in entries {
                    let func = program.function(entry).func_pointer() as u64;
                    program.table[((entry - BASE) / 4) as usize] = func | 1;
                }
                program
            }

            /// The compiled function at `pc`.
            fn function(&mut self, pc: u64) -> &TranslatedFunction {
                let (translator, code) = (&self.translator, &self.code);
                self.functions.entry(pc).or_insert_with(|| {
                    translator
                        .translate_function(pc, true, |addr| {
                            let index = usize::try_from(addr.checked_sub(BASE)? / 4).ok()?;
                            code.get(index).copied()
                        })
                        .expect("translation succeeds")
                })
            }

            /// Run the function at [`BASE`] until it returns or the context stops.
            /// Returns the guest addresses the dispatch loop had to enter.
            fn run(&mut self, ctx: &NativeContext) -> Vec<u64> {
                ctx.set_fast_table(self.table.as_ptr() as u64, BASE, self.table.len() as u64);
                ctx.set_x(30, END);
                let mut dispatched = Vec::new();
                let mut pc = BASE;
                while pc != END && pc != 0 {
                    assert!(dispatched.len() < 10_000, "runaway guest program");
                    dispatched.push(pc);
                    let func = self.function(pc).func();
                    // SAFETY: matching guest ABI; `ctx`, the table, and every
                    // function in it live for the call.
                    pc = unsafe { func(ctx.base_ptr()) };
                    assert_eq!(ctx.call_depth(), 0, "every native frame is gone");
                    assert!(ctx.get_counter() >= 0, "the budget never turns negative");
                    if ctx.get_counter() == 0 {
                        ctx.set_counter(NativeContext::MIN_COUNT_FOR_CHECK);
                    }
                }
                dispatched
            }
        }

        /// Returns `(X0 + 1) * 2 + 3 + 1`, making three calls to two helpers.
        fn arithmetic_program() -> Program {
            Program::new(
                &[
                    SAVE_LR_X19,
                    bl(0x1004, 0x101C),
                    bl(0x1008, 0x1024),
                    add_x0(3),
                    bl(0x1010, 0x101C),
                    LOAD_LR_X19,
                    RET,
                    // 0x101C
                    add_x0(1),
                    RET,
                    // 0x1024
                    0x8B00_0000, // ADD X0, X0, X0
                    RET,
                ],
                &[BASE, 0x101C, 0x1024],
            )
        }

        #[test]
        fn a_function_with_calls_is_one_unit_entered_once() {
            let mut program = arithmetic_program();
            assert_eq!(
                program.function(BASE).guest_size(),
                0x1C,
                "the calls do not split the function"
            );
            let ctx = NativeContext::new();
            ctx.set_x(0, 5);
            assert_eq!(program.run(&ctx), [BASE]);
            assert_eq!(ctx.get_x(0), 16);
        }

        #[test]
        fn an_exhausted_budget_refills_inline_without_unwinding() {
            use std::sync::atomic::{AtomicU32, Ordering};

            let mut program = arithmetic_program();
            let ctx = NativeContext::new();
            ctx.set_x(0, 5);
            // Exhausted on the first call; `emit_fast_table_lookup` refills the
            // budget inline via `check_synchronization` with zero host-stack unwinds.
            ctx.set_counter(0);

            static SYNC_CALLS: AtomicU32 = AtomicU32::new(0);
            SYNC_CALLS.store(0, Ordering::SeqCst);
            crate::instructions::set_synchronization_handler(Box::new(|| {
                SYNC_CALLS.fetch_add(1, Ordering::SeqCst);
            }));
            let dispatched = program.run(&ctx);
            crate::instructions::clear_synchronization_handler();

            assert_eq!(dispatched, [BASE], "inline budget refill must not unwind");
            assert_eq!(SYNC_CALLS.load(Ordering::SeqCst), 1);
            assert_eq!(ctx.get_x(0), 16);
        }

        #[test]
        fn budget_refill_stopping_context_unwinds_all_frames() {
            let mut program = arithmetic_program();
            let ctx = NativeContext::new();
            ctx.set_x(0, 5);
            ctx.set_counter(0);

            let ctx_ptr = std::ptr::from_ref(&ctx);
            crate::instructions::set_synchronization_handler(Box::new(move || {
                // SAFETY: `ctx` outlives the run this handler executes in.
                unsafe { (*ctx_ptr).stop_running() };
            }));
            let dispatched = program.run(&ctx);
            crate::instructions::clear_synchronization_handler();

            assert_eq!(dispatched, [BASE]);
            assert_eq!(ctx.get_x(0), 5, "stopped before the first callee ran");
        }

        #[test]
        fn resolve_jit_target_chains_missing_target_without_unwinding() {
            use std::sync::atomic::{AtomicU32, Ordering};

            let mut program = arithmetic_program();
            // Clear 0x1024 from the flat table so `lower_guest_call` misses
            // and enters its cold `resolve_jit_target` path.
            program.table[(0x1024 - BASE as usize) / 4] = 0;
            let callee_ptr = program.function(0x1024).func_pointer() as u64;

            static RESOLVE_CALLS: AtomicU32 = AtomicU32::new(0);
            RESOLVE_CALLS.store(0, Ordering::SeqCst);
            crate::instructions::set_jit_resolve_handler(Box::new(move |target| {
                RESOLVE_CALLS.fetch_add(1, Ordering::SeqCst);
                if target == 0x1024 { callee_ptr } else { 0 }
            }));

            let ctx = NativeContext::new();
            ctx.set_x(0, 5);
            let dispatched = program.run(&ctx);
            crate::instructions::clear_jit_resolve_handler();

            assert_eq!(
                dispatched,
                [BASE],
                "resolve_jit_target must invoke the resolved callee natively without unwinding"
            );
            assert_eq!(RESOLVE_CALLS.load(Ordering::SeqCst), 1);
            assert_eq!(ctx.get_x(0), 16);
        }

        #[test]
        fn a_call_to_a_function_not_in_the_table_is_dispatched() {
            let mut program = arithmetic_program();
            program.table[(0x1024 - BASE as usize) / 4] = 0;
            let ctx = NativeContext::new();
            ctx.set_x(0, 5);
            assert_eq!(program.run(&ctx), [BASE, 0x1024, 0x100C]);
            assert_eq!(ctx.get_x(0), 16);
        }

        #[test]
        fn a_shared_helper_returns_to_each_of_its_callers() {
            let mut program = Program::new(
                &[
                    SAVE_LR_X19,
                    bl(0x1004, 0x1014),
                    bl(0x1008, 0x1028),
                    LOAD_LR_X19,
                    RET,
                    // 0x1014
                    SAVE_LR_X20,
                    bl(0x1018, 0x103C),
                    add_x0(0x10),
                    LOAD_LR_X20,
                    RET,
                    // 0x1028
                    SAVE_LR_X20,
                    bl(0x102C, 0x103C),
                    add_x0(0x100),
                    LOAD_LR_X20,
                    RET,
                    // 0x103C
                    add_x0(1),
                    RET,
                ],
                &[BASE, 0x1014, 0x1028, 0x103C],
            );
            let ctx = NativeContext::new();
            assert_eq!(program.run(&ctx), [BASE]);
            assert_eq!(ctx.get_x(0), 0x112);
        }

        #[test]
        fn a_tail_called_function_returns_to_the_original_caller() {
            const FAR: u64 = 0x2400;
            let main_and_callee = |tail_call: u32| {
                let mut code = vec![
                    SAVE_LR_X19,
                    bl(0x1004, 0x1014),
                    add_x0(3),
                    LOAD_LR_X19,
                    RET,
                    // 0x1014
                    add_x0(0x10),
                    tail_call,
                ];
                code.resize(((FAR - BASE) / 4) as usize, 0);
                code.extend([add_x0(0x100), RET]);
                code
            };
            // Both are too far away, or not known, to be decoded as one function.
            let direct = 0x1400_0000 | ((FAR - 0x1018) / 4) as u32; // B FAR
            let indirect = 0xD61F_0020; // BR X1
            for tail_call in [direct, indirect] {
                let mut program = Program::new(&main_and_callee(tail_call), &[BASE, 0x1014, FAR]);
                let ctx = NativeContext::new();
                ctx.set_x(1, FAR);
                assert_eq!(program.run(&ctx), [BASE], "{tail_call:#010x}");
                assert_eq!(ctx.get_x(0), 0x113, "{tail_call:#010x}");
            }
        }

        #[test]
        fn a_nonlocal_return_unwinds_to_wherever_it_leads() {
            let code = |movz_lr: u32| {
                [
                    SAVE_LR_X19,
                    bl(0x1004, 0x1020),
                    add_x0(1),
                    LOAD_LR_X19,
                    RET,
                    // 0x1014
                    add_x0(0x100),
                    LOAD_LR_X19,
                    RET,
                    // 0x1020
                    bl(0x1020, 0x102C),
                    add_x0(0x10),
                    RET,
                    // 0x102C
                    movz_lr,
                    RET,
                ]
            };
            let entries = [BASE, 0x1020, 0x102C];

            // To code no frame is waiting to continue at: MOVZ X30, #0x1014.
            let mut program = Program::new(&code(0xD282_029E), &entries);
            let ctx = NativeContext::new();
            assert_eq!(program.run(&ctx), [BASE, 0x1014]);
            assert_eq!(ctx.get_x(0), 0x100);

            // Past one frame, to the call its caller made: MOVZ X30, #0x1008.
            let mut program = Program::new(&code(0xD282_011E), &entries);
            let ctx = NativeContext::new();
            assert_eq!(program.run(&ctx), [BASE]);
            assert_eq!(ctx.get_x(0), 1);
        }

        /// A context whose `SP` is at the top of `stack`.
        fn context_with_stack(stack: &mut [u64]) -> NativeContext {
            let ctx = NativeContext::new();
            ctx.set_memory_base(stack.as_mut_ptr() as u64);
            ctx.set_x(31, std::mem::size_of_val(stack) as u64);
            ctx
        }

        #[test]
        fn recursion_deeper_than_the_native_limit_is_exact() {
            // sum(n) = n == 0 ? 0 : n + sum(n - 1)
            let mut program = Program::new(
                &[
                    0xB400_00C0, // CBZ X0, 0x1018
                    0xA9BF_7BE0, // STP X0, X30, [SP, #-16]!
                    0xD100_0400, // SUB X0, X0, #1
                    bl(0x100C, BASE),
                    0xA8C1_7BE1, // LDP X1, X30, [SP], #16
                    0x8B01_0000, // ADD X0, X0, X1
                    RET,
                ],
                &[BASE],
            );
            const {
                assert!(NativeContext::MAX_CALL_DEPTH > 200);
                assert!(NativeContext::MAX_CALL_DEPTH < 300);
            }
            for (n, unwinds) in [(20, false), (65, false), (200, false), (300, true)] {
                let mut stack = vec![0u64; 1024];
                let ctx = context_with_stack(&mut stack);
                let stack_top = ctx.get_x(31);
                ctx.set_x(0, n);
                let dispatched = program.run(&ctx);
                assert_eq!(dispatched.len() > 1, unwinds, "n={n}");
                assert_eq!(ctx.get_x(0), n * (n + 1) / 2, "n={n}");
                assert_eq!(ctx.get_x(31), stack_top, "n={n}");
            }
        }

        #[test]
        fn doubly_recursive_calls_are_exact_across_budget_refills() {
            use std::sync::atomic::{AtomicU32, Ordering};

            // fib(n) = n < 2 ? n : fib(n - 1) + fib(n - 2)
            let mut program = Program::new(
                &[
                    0xF100_081F, // CMP X0, #2
                    0x5400_0143, // B.LO 0x102C
                    0xA9BF_7BE0, // STP X0, X30, [SP, #-16]!
                    0xD100_0400, // SUB X0, X0, #1
                    bl(0x1010, BASE),
                    0xF940_03E1, // LDR X1, [SP]
                    0xF900_03E0, // STR X0, [SP]
                    0xD100_0820, // SUB X0, X1, #2
                    bl(0x1020, BASE),
                    0xA8C1_7BE1, // LDP X1, X30, [SP], #16
                    0x8B01_0000, // ADD X0, X0, X1
                    RET,
                ],
                &[BASE],
            );
            let mut stack = vec![0u64; 1024];
            let ctx = context_with_stack(&mut stack);
            ctx.set_x(0, 16);
            // Seed a small initial budget so the 3,192 recursive calls trigger
            // inline `check_synchronization` refill without unwinding to the
            // dispatcher.
            ctx.set_counter(100);

            static REFILLS: AtomicU32 = AtomicU32::new(0);
            REFILLS.store(0, Ordering::SeqCst);
            crate::instructions::set_synchronization_handler(Box::new(|| {
                REFILLS.fetch_add(1, Ordering::SeqCst);
            }));
            let dispatched = program.run(&ctx);
            crate::instructions::clear_synchronization_handler();

            assert_eq!(
                dispatched,
                [BASE],
                "inline budget refill keeps call stack intact"
            );
            assert!(
                REFILLS.load(Ordering::SeqCst) >= 1,
                "budget refilled inline"
            );
            assert_eq!(ctx.get_x(0), 987);
        }

        #[test]
        fn recursive_fibonacci_never_leaves_for_the_dispatcher() {
            // As above, with both values held in callee-saved registers.
            let mut program = Program::new(
                &[
                    0xF100_081F, // CMP X0, #2
                    0x5400_0183, // B.LO 0x1034
                    0xA9BE_7BFD, // STP X29, X30, [SP, #-32]!
                    0xA901_53F3, // STP X19, X20, [SP, #16]
                    0xAA00_03F3, // MOV X19, X0
                    0xD100_0400, // SUB X0, X0, #1
                    bl(0x1018, BASE),
                    0xAA00_03F4, // MOV X20, X0
                    0xD100_0A60, // SUB X0, X19, #2
                    bl(0x1024, BASE),
                    0x8B14_0000, // ADD X0, X0, X20
                    0xA941_53F3, // LDP X19, X20, [SP, #16]
                    0xA8C2_7BFD, // LDP X29, X30, [SP], #32
                    RET,
                ],
                &[BASE],
            );
            for (n, expected) in [(0, 0), (1, 1), (2, 1), (10, 55), (20, 6765)] {
                let mut stack = vec![0u64; 1024];
                let ctx = context_with_stack(&mut stack);
                let stack_top = ctx.get_x(31);
                ctx.set_x(0, n);
                ctx.set_x(19, 0x1919);
                ctx.set_x(20, 0x2020);
                assert_eq!(program.run(&ctx), [BASE], "n={n}");
                assert_eq!(ctx.get_x(0), expected, "n={n}");
                assert_eq!([19, 20].map(|n| ctx.get_x(n)), [0x1919, 0x2020], "n={n}");
                assert_eq!(ctx.get_x(31), stack_top, "n={n}");
            }
        }

        #[test]
        fn a_loop_calls_natively_again_after_unwinding() {
            let mut program = Program::new(
                &[
                    SAVE_LR_X19,
                    bl(0x1004, 0x1018),
                    0xF100_0421, // SUBS X1, X1, #1
                    0x54FF_FFC1, // B.NE 0x1004
                    LOAD_LR_X19,
                    RET,
                    // 0x1018
                    0x8B01_0000, // ADD X0, X0, X1
                    RET,
                ],
                &[BASE, 0x1018],
            );
            let ctx = NativeContext::new();
            ctx.set_x(1, 2000);
            let dispatched = program.run(&ctx);
            assert_eq!(ctx.get_x(0), 2000 * 2001 / 2);
            // Two entries per exhausted budget, not two per iteration.
            assert!(dispatched.len() < 10, "{dispatched:#x?}");
        }

        /// Calls a function that makes a supervisor call, with work after both.
        fn supervisor_call_program() -> Program {
            Program::new(
                &[
                    SAVE_LR_X19,
                    bl(0x1004, 0x1014),
                    add_x0(1),
                    LOAD_LR_X19,
                    RET,
                    // 0x1014
                    0xD400_0001, // SVC #0
                    add_x0(0x10),
                    RET,
                ],
                &[BASE, 0x1014],
            )
        }

        #[test]
        fn a_nested_supervisor_call_continues_with_its_results() {
            let mut program = supervisor_call_program();
            let ctx = NativeContext::new();
            let ctx_ptr = std::ptr::from_ref(&ctx);
            crate::instructions::set_supervisor_call_handler(Box::new(move |_addr, _imm| {
                // SAFETY: `ctx` outlives the run this handler is called in.
                unsafe { (*ctx_ptr).set_x(0, 0x4000) };
            }));
            let dispatched = program.run(&ctx);
            crate::instructions::clear_supervisor_call_handler();
            assert_eq!(dispatched, [BASE]);
            assert_eq!(ctx.get_x(0), 0x4011);
        }

        #[test]
        fn stopping_the_context_unwinds_every_frame() {
            let mut program = supervisor_call_program();
            let ctx = NativeContext::new();
            let ctx_ptr = std::ptr::from_ref(&ctx);
            crate::instructions::set_supervisor_call_handler(Box::new(move |_addr, _imm| {
                // SAFETY: `ctx` outlives the run this handler is called in.
                unsafe { (*ctx_ptr).stop_running() };
            }));
            let dispatched = program.run(&ctx);
            crate::instructions::clear_supervisor_call_handler();
            assert_eq!(dispatched, [BASE]);
            assert_eq!(ctx.get_x(0), 0, "no guest code runs after the stop");
        }

        #[test]
        fn invalidating_instructions_leaves_every_frame() {
            let mut program = Program::new(
                &[
                    SAVE_LR_X19,
                    bl(0x1004, 0x1010),
                    LOAD_LR_X19,
                    RET,
                    // 0x1010
                    0xD50B_7520, // IC IVAU, X0
                    add_x0(1),
                    RET,
                ],
                &[BASE, 0x1010],
            );
            let ctx = NativeContext::new();
            assert_eq!(program.run(&ctx), [BASE, 0x1014, 0x1008]);
            assert_eq!(ctx.get_x(0), 1);
        }

        #[test]
        fn a_rounding_mode_set_by_a_callee_applies_after_the_call() {
            const RMODE_MASK: u32 = 0b11 << 22;
            const ROUND_UP: u32 = 0b01 << 22;
            // 1.0 / 3.0 rounded to nearest and up.
            const NEAREST: u64 = 0x3FD5_5555_5555_5555;
            const UP: u64 = 0x3FD5_5555_5555_5556;

            let mut program = Program::new(
                &[
                    SAVE_LR_X19,
                    0x1E62_1820, // FDIV D0, D1, D2
                    bl(0x1008, 0x1018),
                    0x1E62_1823, // FDIV D3, D1, D2
                    LOAD_LR_X19,
                    RET,
                    // 0x1018
                    0xD51B_4401, // MSR FPCR, X1
                    RET,
                ],
                &[BASE, 0x1018],
            );
            for (before, after, expected) in [
                (0, ROUND_UP, [NEAREST, UP]),
                (ROUND_UP, 0, [UP, NEAREST]),
                (ROUND_UP, ROUND_UP, [UP, UP]),
            ] {
                let ctx = NativeContext::new();
                ctx.set_fp_state(before, RMODE_MASK);
                ctx.set_x(1, u64::from(after));
                ctx.set_v(1, V128::from_f64(1.0, 0.0));
                ctx.set_v(2, V128::from_f64(3.0, 0.0));
                assert_eq!(program.run(&ctx), [BASE]);
                let quotients = [ctx.get_v(0).get_u64_e0(), ctx.get_v(3).get_u64_e0()];
                assert_eq!(quotients, expected, "{before:#x} -> {after:#x}");
                assert_eq!(
                    crate::instructions::arm_fp_mode::host_get_mxcsr() & 0xE040,
                    0,
                    "the host FP mode is restored on exit"
                );
            }
        }

        const FPCR_MASK: u32 = FLUSH_TO_ZERO | (0b11 << 22);
        const FLUSH_TO_ZERO: u32 = 1 << 24;
        const SIGN: u64 = 1 << 63;

        /// `MSR FPCR, Xt`.
        const fn msr_fpcr(rt: u32) -> u32 {
            0xD51B_4400 | rt
        }

        /// `FDIV Vd.2D, V1.2D, V2.2D`, which [`fp_context`] makes `[0.1, -0.1]`.
        const fn divide(rd: u32) -> u32 {
            0x6E62_FC20 | rd
        }

        /// `FMUL Vd.2D, V3.2D, V4.2D`, which [`fp_context`] makes a subnormal and its
        /// negative.
        const fn multiply(rd: u32) -> u32 {
            0x6E64_DC60 | rd
        }

        /// A context in the FP mode `fpcr`, with the operands of [`divide`] and
        /// [`multiply`].
        fn fp_context(fpcr: u32) -> NativeContext {
            let ctx = NativeContext::new();
            ctx.set_fp_state(fpcr, FPCR_MASK);
            ctx.set_v(1, V128::from_f64(1.0, -1.0));
            ctx.set_v(2, V128::from_f64(10.0, 10.0));
            ctx.set_v(3, V128::from_f64(f64::MIN_POSITIVE, -f64::MIN_POSITIVE));
            ctx.set_v(4, V128::from_f64(0.5, 0.5));
            ctx
        }

        /// The result of [`divide`] in the FP mode `fpcr`. No two rounding modes agree.
        fn quotient(fpcr: u32) -> V128 {
            const DOWN: u64 = 0x3FB9_9999_9999_9999;
            const UP: u64 = 0x3FB9_9999_9999_999A;
            match (fpcr >> 22) & 0b11 {
                0 => V128::from_u64(UP, SIGN | UP),
                1 => V128::from_u64(UP, SIGN | DOWN),
                2 => V128::from_u64(DOWN, SIGN | UP),
                _ => V128::from_u64(DOWN, SIGN | DOWN),
            }
        }

        /// The result of [`multiply`] in the FP mode `fpcr`.
        fn product(fpcr: u32) -> V128 {
            let magnitude = if fpcr & FLUSH_TO_ZERO == 0 {
                1 << 51
            } else {
                0
            };
            V128::from_u64(magnitude, SIGN | magnitude)
        }

        /// The rounding-mode and flush-to-zero bits of the host MXCSR.
        fn host_fp_mode() -> u32 {
            crate::instructions::arm_fp_mode::host_get_mxcsr() & 0xE040
        }

        #[test]
        fn every_fp_mode_change_applies_across_calls_and_returns() {
            const SET_MODE: u64 = 0x1038;
            const COMPUTE: u64 = 0x1040;
            let code = [
                SAVE_LR_X19,
                divide(16),
                multiply(17),
                bl(0x100C, SET_MODE),
                divide(18),
                multiply(19),
                bl(0x1018, COMPUTE),
                divide(20),
                multiply(21),
                msr_fpcr(3),
                divide(22),
                multiply(23),
                LOAD_LR_X19,
                RET,
                // 0x1038: has no FP arithmetic of its own.
                msr_fpcr(1),
                RET,
                // 0x1040
                divide(24),
                multiply(25),
                msr_fpcr(2),
                divide(26),
                multiply(27),
                RET,
            ];
            let modes = [0, FLUSH_TO_ZERO]
                .into_iter()
                .flat_map(|flush| (0u32..4).map(move |rmode| (rmode << 22) | flush))
                .collect::<Vec<_>>();

            // With native calls, and with every call leaving for the dispatcher.
            for (entries, dispatched) in [
                (&[BASE, SET_MODE, COMPUTE][..], &[BASE][..]),
                (&[BASE], &[BASE, SET_MODE, 0x1010, COMPUTE, 0x101C]),
            ] {
                let mut program = Program::new(&code, entries);
                for combination in 0..modes.len().pow(4) {
                    let [first, second, third, fourth] =
                        [1, 8, 64, 512].map(|place| modes[combination / place % 8]);
                    let ctx = fp_context(first);
                    ctx.set_x(1, u64::from(second));
                    ctx.set_x(2, u64::from(third));
                    ctx.set_x(3, u64::from(fourth));
                    assert_eq!(program.run(&ctx), dispatched);

                    for (register, mode) in [
                        (16, first),
                        (18, second),
                        (24, second),
                        (26, third),
                        (20, third),
                        (22, fourth),
                    ] {
                        let name = format!(
                            "V{register} {first:#x} -> {second:#x} -> {third:#x} -> {fourth:#x}"
                        );
                        assert_eq!(ctx.get_v(register), quotient(mode), "{name}");
                        assert_eq!(ctx.get_v(register + 1), product(mode), "{name}");
                    }
                    assert_eq!(ctx.get_fp_state(FPCR_MASK), fourth);
                    assert_eq!(host_fp_mode(), 0, "the host FP mode is restored on exit");
                }
            }
        }

        #[test]
        fn host_code_run_by_a_call_or_after_a_stop_sees_the_default_fp_mode() {
            use std::cell::Cell;
            use std::rc::Rc;

            const ROUND_UP_AND_FLUSH: u32 = FLUSH_TO_ZERO | (0b01 << 22);
            const ROUND_DOWN: u32 = 0b10 << 22;

            for fpcr in [0, ROUND_UP_AND_FLUSH, ROUND_DOWN] {
                for stop in [false, true] {
                    let mut program = Program::new(
                        &[
                            SAVE_LR_X19,
                            divide(16),
                            bl(0x1008, 0x1018),
                            divide(17),
                            LOAD_LR_X19,
                            RET,
                            // 0x1018
                            add_x0(1),
                            RET,
                        ],
                        &[BASE, 0x1018],
                    );
                    let ctx = fp_context(fpcr);
                    // An exhausted budget makes the call run the handler first.
                    ctx.set_counter(0);
                    let seen = Rc::new(Cell::new(None));
                    let handler_seen = Rc::clone(&seen);
                    let ctx_ptr = std::ptr::from_ref(&ctx);
                    crate::instructions::set_synchronization_handler(Box::new(move || {
                        handler_seen.set(Some(host_fp_mode()));
                        if stop {
                            // SAFETY: `ctx` outlives the run this handler executes in.
                            unsafe { (*ctx_ptr).stop_running() };
                        }
                    }));
                    assert_eq!(program.run(&ctx), [BASE]);
                    crate::instructions::clear_synchronization_handler();

                    let name = format!("fpcr={fpcr:#x} stop={stop}");
                    assert_eq!(seen.get(), Some(0), "{name}: during the call");
                    assert_eq!(host_fp_mode(), 0, "{name}: afterwards");
                    assert_eq!(ctx.get_v(16), quotient(fpcr), "{name}");
                    let after_call = if stop {
                        V128::from_u64(0, 0)
                    } else {
                        quotient(fpcr)
                    };
                    assert_eq!(ctx.get_v(17), after_call, "{name}");
                }

                // A loop whose back-edge finds the context stopped.
                let mut program = Program::new(&[divide(16), 0x17FF_FFFF], &[BASE]);
                let ctx = fp_context(fpcr);
                ctx.stop_running();
                assert_eq!(program.run(&ctx), [BASE]);
                assert_eq!(ctx.get_v(16), quotient(fpcr), "fpcr={fpcr:#x}");
                assert_eq!(host_fp_mode(), 0, "fpcr={fpcr:#x}");
            }
        }

        #[test]
        fn every_host_handler_sees_the_default_fp_mode_and_the_guest_keeps_its_own() {
            use std::cell::RefCell;
            use std::rc::Rc;

            const CALLEE: u64 = 0x1028;
            let code = [
                SAVE_LR_X19,
                divide(16),
                0xD400_0001, // SVC #0
                divide(17),
                0xD50B_7520, // IC IVAU, X0
                divide(18),
                0xD63F_0020, // BLR X1
                divide(19),
                LOAD_LR_X19,
                RET,
                // 0x1028: only the resolver knows it.
                divide(20),
                RET,
            ];
            for fpcr in [0, FLUSH_TO_ZERO | (0b01 << 22), 0b10 << 22, 0b11 << 22] {
                // The callee is compiled by either tier.
                for high_cq in [false, true] {
                    let mut program = Program::new(&code, &[BASE]);
                    let callee = program
                        .translator
                        .translate_function(CALLEE, high_cq, |addr| {
                            code.get((addr - BASE) as usize / 4).copied()
                        })
                        .expect("translation succeeds");
                    let callee_ptr = callee.func_pointer() as u64;

                    let seen = Rc::new(RefCell::new(Vec::new()));
                    let record = |name: &'static str| {
                        let seen = Rc::clone(&seen);
                        move || seen.borrow_mut().push((name, host_fp_mode()))
                    };
                    let svc = record("SVC");
                    let ic = record("IC");
                    let resolve = record("resolve");
                    crate::instructions::set_supervisor_call_handler(Box::new(move |_, _| svc()));
                    crate::instructions::set_cache_invalidation_handler(Box::new(move |_, _| ic()));
                    crate::instructions::set_jit_resolve_handler(Box::new(move |target| {
                        resolve();
                        if target == CALLEE { callee_ptr } else { 0 }
                    }));

                    let ctx = fp_context(fpcr);
                    ctx.set_x(1, CALLEE);
                    let dispatched = program.run(&ctx);

                    crate::instructions::clear_supervisor_call_handler();
                    crate::instructions::clear_cache_invalidation_handler();
                    crate::instructions::clear_jit_resolve_handler();

                    let name = format!("fpcr={fpcr:#x} high_cq={high_cq}");
                    assert!(!dispatched.contains(&CALLEE), "{name}: called natively");
                    assert_eq!(
                        *seen.borrow(),
                        [("SVC", 0), ("IC", 0), ("resolve", 0)],
                        "{name}"
                    );
                    for register in 16..=20 {
                        assert_eq!(ctx.get_v(register), quotient(fpcr), "{name}: V{register}");
                    }
                    assert_eq!(host_fp_mode(), 0, "{name}: afterwards");
                }

                // Instructions that leave at their own address: BRK #0 and UDF #0.
                for trap in [0xD420_0000, 0x0000_0000] {
                    let mut program = Program::new(&[divide(16), trap], &[BASE]);
                    let seen = Rc::new(RefCell::new(Vec::new()));
                    let (brk_seen, udf_seen) = (Rc::clone(&seen), Rc::clone(&seen));
                    crate::instructions::set_break_handler(Box::new(move |_, _| {
                        brk_seen.borrow_mut().push(host_fp_mode());
                    }));
                    crate::instructions::set_undefined_handler(Box::new(move |_, _| {
                        udf_seen.borrow_mut().push(host_fp_mode());
                    }));
                    let ctx = fp_context(fpcr);
                    // SAFETY: matching guest ABI; `ctx` and the function live for the call.
                    let next_pc = unsafe { program.function(BASE).execute(ctx.base_ptr()) };
                    crate::instructions::clear_break_handler();
                    crate::instructions::clear_undefined_handler();

                    let name = format!("fpcr={fpcr:#x} trap={trap:#010x}");
                    assert_eq!(next_pc, BASE + 4, "{name}");
                    assert_eq!(*seen.borrow(), [0], "{name}");
                    assert_eq!(ctx.get_v(16), quotient(fpcr), "{name}");
                    assert_eq!(host_fp_mode(), 0, "{name}: afterwards");
                }
            }
        }
    }

    #[test]
    fn lse_atomics_and_tso_barriers_are_exact_across_all_widths() {
        // Encode an A64 LSE atomic RMW instruction:
        //   size[31:30] 111000 A[23] R[22] 1 Rs[20:16] 0 opc[14:12] 00 Rn[9:5] Rt[4:0]
        const fn lse(size: u32, acq: u32, rel: u32, rs: u32, opc: u32, rn: u32, rt: u32) -> u32 {
            (size << 30)
                | (0b11_1000 << 24)
                | (acq << 23)
                | (rel << 22)
                | (1 << 21)
                | (rs << 16)
                | (opc << 12)
                | (rn << 5)
                | rt
        }
        // DMB <CRm>
        const fn dmb(crm: u32) -> u32 {
            0xD503_30BF | (crm << 8)
        }
        // STLR{B,H,,} Rt, [Rn] / LDAR{B,H,,} Rt, [Rn]
        const fn stlr(size: u32, rn: u32, rt: u32) -> u32 {
            (size << 30) | 0x089F_FC00 | (rn << 5) | rt
        }
        const fn ldar(size: u32, rn: u32, rt: u32) -> u32 {
            (size << 30) | 0x08DF_FC00 | (rn << 5) | rt
        }

        const OPC_LDADD: u32 = 0b0000;
        const OPC_LDCLR: u32 = 0b0001;
        const OPC_LDEOR: u32 = 0b0010;
        const OPC_LDSET: u32 = 0b0011;
        const OPC_LDSMAX: u32 = 0b0100;
        const OPC_LDSMIN: u32 = 0b0101;
        const OPC_LDUMAX: u32 = 0b0110;
        const OPC_LDUMIN: u32 = 0b0111;
        const OPC_SWP: u32 = 0b1000;

        let translator = Translator::new();
        for high_cq in [false, true] {
            for size in 0u32..4 {
                let width_bits = 8u32 << size;
                let mask: u64 = if width_bits == 64 {
                    u64::MAX
                } else {
                    (1u64 << width_bits) - 1
                };
                let sign_ext = |v: u64| -> i64 {
                    let shift = 64 - width_bits;
                    ((v << shift) as i64) >> shift
                };

                // Test native atomic_rmw ops (LDADD, SWP, LDCLR, LDSET, LDEOR) and
                // CAS-loop minmax ops (LDSMAX, LDSMIN, LDUMAX, LDUMIN), all with
                // Acquire+Release (`A=1, R=1`), plus TSO-elided DMBs and STLR/LDAR.
                for (opc, name) in [
                    (OPC_LDADD, "LDADDAL"),
                    (OPC_SWP, "SWPAL"),
                    (OPC_LDCLR, "LDCLRAL"),
                    (OPC_LDSET, "LDSETAL"),
                    (OPC_LDEOR, "LDEORAL"),
                    (OPC_LDSMAX, "LDSMAXAL"),
                    (OPC_LDSMIN, "LDSMINAL"),
                    (OPC_LDUMAX, "LDUMAXAL"),
                    (OPC_LDUMIN, "LDUMINAL"),
                ] {
                    // X0 = guest addr, X1 = Rs (operand), X2 = Rt (old out)
                    let code = [
                        dmb(9),  // DMB ISHLD (elided on x86-64 TSO)
                        dmb(10), // DMB ISHST (elided on x86-64 TSO)
                        dmb(13), // DMB LD    (elided on x86-64 TSO)
                        dmb(14), // DMB ST    (elided on x86-64 TSO)
                        dmb(11), // DMB ISH   (full fence)
                        lse(size, 1, 1, 1, opc, 0, 2),
                        RET,
                    ];
                    let func = compile_at_zero(&translator, &code, high_cq);

                    // Sentinel bytes around slot offset 8 ensure 8/16/32-bit
                    // atomics never clobber neighbouring bytes.
                    let init_full: u64 = 0xA55A_C33C_F00F_1289;
                    let rhs_full: u64 = 0x3377_99BB_0F55_EE71;
                    let mut mem = [0xEEu8; 32];
                    mem[8..16].copy_from_slice(&init_full.to_le_bytes());

                    let ctx = NativeContext::new();
                    ctx.set_memory_base(mem.as_mut_ptr() as u64);
                    ctx.set_x(0, 8);
                    ctx.set_x(1, rhs_full);
                    ctx.set_x(2, 0xDEAD_BEEF_DEAD_BEEF);
                    // SAFETY: matching guest ABI; `ctx` and `mem` live for the call.
                    unsafe { func.execute(ctx.base_ptr()) };

                    let old = init_full & mask;
                    let rhs = rhs_full & mask;
                    let expected_new = match opc {
                        OPC_LDADD => old.wrapping_add(rhs) & mask,
                        OPC_SWP => rhs,
                        OPC_LDCLR => (old & !rhs) & mask,
                        OPC_LDSET => (old | rhs) & mask,
                        OPC_LDEOR => (old ^ rhs) & mask,
                        OPC_LDSMAX => {
                            if sign_ext(old) > sign_ext(rhs) {
                                old
                            } else {
                                rhs
                            }
                        }
                        OPC_LDSMIN => {
                            if sign_ext(old) < sign_ext(rhs) {
                                old
                            } else {
                                rhs
                            }
                        }
                        OPC_LDUMAX => old.max(rhs),
                        OPC_LDUMIN => old.min(rhs),
                        _ => unreachable!(),
                    };

                    assert_eq!(
                        ctx.get_x(2),
                        old,
                        "{name} size={size} high_cq={high_cq}: returned old value"
                    );
                    let after_full = u64::from_le_bytes(mem[8..16].try_into().unwrap());
                    let expected_full = (init_full & !mask) | expected_new;
                    assert_eq!(
                        after_full, expected_full,
                        "{name} size={size} high_cq={high_cq}: updated memory without clobbering neighbours"
                    );
                    assert!(mem[..8].iter().all(|&b| b == 0xEE));
                    assert!(mem[16..].iter().all(|&b| b == 0xEE));
                }

                // Also verify STLR (x86-64 XCHG) + LDAR (TSO plain load) round-trip
                // across all 4 widths without clobbering adjacent bytes.
                let stlr_ldar = [stlr(size, 0, 1), ldar(size, 0, 2), RET];
                let func = compile_at_zero(&translator, &stlr_ldar, high_cq);
                let mut mem = [0xAAu8; 24];
                let val_full: u64 = 0x1122_3344_5566_7788;
                let ctx = NativeContext::new();
                ctx.set_memory_base(mem.as_mut_ptr() as u64);
                ctx.set_x(0, 8);
                ctx.set_x(1, val_full);
                // SAFETY: matching guest ABI; `ctx` and `mem` live for the call.
                unsafe { func.execute(ctx.base_ptr()) };
                assert_eq!(ctx.get_x(2), val_full & mask, "STLR/LDAR size={size}");
                let stored = u64::from_le_bytes(mem[8..16].try_into().unwrap());
                let untouched = u64::from_le_bytes([0xAA; 8]);
                assert_eq!(
                    stored,
                    (untouched & !mask) | (val_full & mask),
                    "STLR size={size} preserves neighbouring bytes"
                );
            }
        }
    }

    #[test]
    fn cntfrq_el0_reads_cached_switch1_and_switch2_frequencies() {
        //   MRS X0, CNTFRQ_EL0 ; 0xD53B_E000
        //   RET                ; 0xD65F_03C0
        const CODE: [u32; 2] = [0xD53B_E000, RET];
        let translator = Translator::new();
        for high_cq in [false, true] {
            let func = compile_at_zero(&translator, &CODE, high_cq);
            let ctx = NativeContext::new();
            // Switch 1 default (19.2 MHz)
            ctx.set_cntfrq(ryujinx_common::performance_counter::SWITCH_CNTFRQ_HZ);
            // SAFETY: matching guest ABI; `ctx` lives for the call.
            unsafe { func.execute(ctx.base_ptr()) };
            assert_eq!(
                ctx.get_x(0),
                19_200_000,
                "Switch 1 CNTFRQ_EL0 high_cq={high_cq}"
            );
            // Switch 2 (31.25 MHz) using the exact same compiled machine code (PPTC-safe!)
            ctx.set_cntfrq(ryujinx_common::performance_counter::SWITCH2_CNTFRQ_HZ);
            // SAFETY: matching guest ABI; `ctx` lives for the call.
            unsafe { func.execute(ctx.base_ptr()) };
            assert_eq!(
                ctx.get_x(0),
                31_250_000,
                "Switch 2 CNTFRQ_EL0 high_cq={high_cq}"
            );
        }
    }

    #[test]
    fn fcvtn_default_fpcr_inline_is_bit_exact_against_soft_float() {
        use crate::instructions::soft_float::fp32_to_fp16;
        use crate::state::{Fpsr, V128};

        //   FCVTN V0.4H, V1.4S
        //   RET
        const CODE: [u32; 2] = [0x0E21_6820, RET];
        let translator = Translator::new();
        let func = compile_at_zero(&translator, &CODE, true);
        let ctx = NativeContext::new();

        // Sweep every sign and critical exponent band (zero, f32 subnormals,
        // f16 underflow/subnormal/normal/overflow boundaries, ties-to-even,
        // infinities, QNaN/SNaN payloads) with low bits below/on/above ties.
        let mut samples = Vec::new();
        for sign in [0u32, 0x8000_0000] {
            for exp in [
                0x00u32, 0x01, 0x65, 0x66, 0x67, 0x68, 0x6F, 0x70, 0x71, 0x7F, 0x80, 0x8E, 0x8F,
                0x90, 0xFE, 0xFF,
            ] {
                for hi_frac in [
                    0x000u32, 0x001, 0x002, 0x1FF, 0x200, 0x201, 0x3FE, 0x3FF, 0x400, 0x7FE, 0x7FF,
                ] {
                    for lo_frac in [0x0000u32, 0x0001, 0x0FFF, 0x1000, 0x1001, 0x1FFF] {
                        let frac = ((hi_frac & 0x3FF) << 13) | lo_frac;
                        let bits = sign | (exp << 23) | frac;
                        samples.push(bits);
                    }
                }
            }
        }
        while samples.len() % 4 != 0 {
            samples.push(0);
        }

        for chunk in samples.chunks_exact(4) {
            ctx.set_fp_state(0, u32::MAX);
            ctx.set_v(1, V128::from_u32(chunk[0], chunk[1], chunk[2], chunk[3]));
            // SAFETY: matching guest ABI; `ctx` lives for the call.
            unsafe { func.execute(ctx.base_ptr()) };

            let mut soft = soft_float_context(0);
            let mut expected_halves = 0u64;
            for (i, &bits) in chunk.iter().enumerate() {
                let h = fp32_to_fp16(f32::from_bits(bits), &mut soft);
                expected_halves |= u64::from(h) << (16 * i);
            }
            assert_eq!(
                ctx.get_v(0),
                V128::from_u64(expected_halves, 0),
                "FCVTN default-FPCR mismatch for {chunk:08x?}"
            );
            assert_eq!(
                ctx.get_fp_state(Fpsr::MASK.bits()),
                soft.fpsr.bits(),
                "FCVTN default-FPCR FPSR mismatch for {chunk:08x?}"
            );
        }
    }
}
