// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! ARM-specific emitter context.
//!
//! `ArmEmitterContext` wraps [`EmitterContext`] and adds ARM-specific
//! state: the current opcode, comparison fusion optimization,
//! `AArch32` IT-block tracking, and QC flag synchronization.
//!
//! This mirrors the C# `ARMeilleure.Translation.ArmEmitterContext` class.

use crate::decoders::{
    AArch32Inst, Condition, InstName, OpCode, OpCode32, OpCode32Simd, OpCodeT16, OpCodeT32,
    RegisterSize,
};
use crate::intermediate_repr::{BasicBlockFrequency, Intrinsic, OperandId, OperandType};
use crate::state::{Aarch32Mode, FpState, PState};
use crate::translation::EmitterContext;

/// Unified opcode wrapper for both `AArch64` and `AArch32` instructions.
///
/// In C#, `OpCode` is the base class for all instructions. In Rust we
/// have separate `OpCode` (A64) and `OpCode32` (A32) enums, so we wrap
/// them here.
#[derive(Debug, Clone, Copy)]
pub enum CurrOp {
    /// `AArch64` instruction.
    A64(OpCode),
    /// `AArch32` (ARM mode) instruction.
    A32(OpCode32),
    /// `AArch32` SIMD / VFP instruction.
    A32Simd(OpCode32Simd),
    /// Thumb-1 (16-bit) instruction.
    T16(OpCodeT16),
    /// Thumb-2 (32-bit) instruction.
    T32(OpCodeT32),
}

impl CurrOp {
    /// Wrap a decoded [`AArch32Inst`] as a [`CurrOp`].
    #[must_use]
    pub const fn from_a32_inst(inst: AArch32Inst) -> Self {
        match inst {
            AArch32Inst::A32(op) => Self::A32(op),
            AArch32Inst::Simd(op) => Self::A32Simd(op),
            AArch32Inst::T16(op) => Self::T16(op),
            AArch32Inst::T32(op) => Self::T32(op),
        }
    }

    /// Get the instruction name.
    #[must_use]
    pub const fn inst_name(&self) -> InstName {
        match self {
            Self::A64(op) => op.inst_name(),
            Self::A32(op) => op.inst_name(),
            Self::A32Simd(op) => op.inst_name(),
            Self::T16(op) => op.inst_name(),
            Self::T32(op) => op.inst_name(),
        }
    }

    /// Get the instruction address.
    #[must_use]
    pub const fn address(&self) -> u64 {
        match self {
            Self::A64(op) => op.address(),
            Self::A32(op) => op.address(),
            Self::A32Simd(op) => op.base().address,
            Self::T16(op) => op.base().address,
            Self::T32(op) => op.base().address,
        }
    }

    /// Get the raw encoded opcode word.
    #[must_use]
    pub const fn raw_op_code(&self) -> u32 {
        match self {
            Self::A64(op) => op.raw_op_code(),
            Self::A32(op) => op.base().raw_op_code,
            Self::A32Simd(op) => op.base().raw_op_code,
            Self::T16(op) => op.base().raw_op_code,
            Self::T32(op) => op.base().raw_op_code,
        }
    }

    /// Get the register size.
    #[must_use]
    pub const fn register_size(&self) -> RegisterSize {
        match self {
            Self::A64(op) => op.register_size(),
            Self::A32(_) | Self::A32Simd(_) | Self::T16(_) | Self::T32(_) => RegisterSize::Int32,
        }
    }

    /// Whether the operand size is 32-bit.
    #[must_use]
    pub const fn is_32bit(&self) -> bool {
        matches!(self.register_size(), RegisterSize::Int32)
    }

    /// Extract the immediate value (A64 ALU immediate only).
    #[must_use]
    pub const fn immediate_value(&self) -> Option<i64> {
        match self {
            Self::A64(op) => op.immediate_value(),
            Self::A32(_) | Self::A32Simd(_) | Self::T16(_) | Self::T32(_) => None,
        }
    }

    /// Get the operand type based on register size.
    #[must_use]
    pub const fn operand_type(&self) -> OperandType {
        match self.register_size() {
            RegisterSize::Int32 => OperandType::I32,
            RegisterSize::Int64 | RegisterSize::Simd64 | RegisterSize::Simd128 => OperandType::I64,
        }
    }

    /// Unwrap as an A64 opcode, or panic.
    ///
    /// # Panics
    ///
    /// Panics if this is not an A64 opcode.
    #[must_use]
    pub const fn as_a64(&self) -> &OpCode {
        match self {
            Self::A64(op) => op,
            Self::A32(_) | Self::A32Simd(_) | Self::T16(_) | Self::T32(_) => {
                panic!("expected A64 opcode")
            }
        }
    }

    /// Unwrap as an A32 opcode, or panic.
    ///
    /// # Panics
    ///
    /// Panics if this is not an A32 opcode.
    #[must_use]
    pub const fn as_a32(&self) -> &OpCode32 {
        match self {
            Self::A32(op) => op,
            Self::A64(_) | Self::A32Simd(_) | Self::T16(_) | Self::T32(_) => {
                panic!("expected A32 opcode")
            }
        }
    }

    /// Unwrap as an A32 SIMD / VFP opcode, or panic.
    ///
    /// # Panics
    ///
    /// Panics if this is not an A32 SIMD opcode.
    #[must_use]
    pub const fn as_a32_simd(&self) -> &OpCode32Simd {
        match self {
            Self::A32Simd(op) => op,
            Self::A64(_) | Self::A32(_) | Self::T16(_) | Self::T32(_) => {
                panic!("expected A32 SIMD opcode")
            }
        }
    }

    /// Unwrap as a T16 opcode, or panic.
    ///
    /// # Panics
    ///
    /// Panics if this is not a T16 opcode.
    #[must_use]
    pub const fn as_t16(&self) -> &OpCodeT16 {
        match self {
            Self::T16(op) => op,
            Self::A64(_) | Self::A32(_) | Self::A32Simd(_) | Self::T32(_) => {
                panic!("expected T16 opcode")
            }
        }
    }

    /// Unwrap as a T32 opcode, or panic.
    ///
    /// # Panics
    ///
    /// Panics if this is not a T32 opcode.
    #[must_use]
    pub const fn as_t32(&self) -> &OpCodeT32 {
        match self {
            Self::T32(op) => op,
            Self::A64(_) | Self::A32(_) | Self::A32Simd(_) | Self::T16(_) => {
                panic!("expected T32 opcode")
            }
        }
    }

    /// Get the instruction size in bytes.
    ///
    /// A64 instructions are always 4 bytes. A32 (ARM mode) instructions
    /// are always 4 bytes. T32 (Thumb-2) are 4 bytes and T16 (Thumb-1)
    /// are 2 bytes.
    #[must_use]
    pub const fn op_code_size_in_bytes(&self) -> u64 {
        match self {
            Self::A64(_) | Self::A32(_) | Self::A32Simd(_) | Self::T32(_) => 4,
            Self::T16(_) => 2,
        }
    }

    /// Whether this is a Thumb instruction (`T16`, `T32`, or SIMD from Thumb).
    #[must_use]
    pub const fn is_thumb(&self) -> bool {
        match self {
            Self::A32Simd(op) => op.base().is_thumb,
            Self::T16(_) | Self::T32(_) => true,
            Self::A64(_) | Self::A32(_) => false,
        }
    }

    /// Get the PC value as seen by the instruction (pipeline offset).
    ///
    /// ARM mode: address + 8, Thumb mode: address + 4.
    #[must_use]
    #[allow(clippy::cast_possible_truncation)]
    pub const fn get_pc(&self) -> u32 {
        match self {
            Self::A64(_) => self.address() as u32 + 4,
            Self::A32(op) => op.base().get_pc(),
            Self::A32Simd(op) => op.base().get_pc(),
            Self::T16(op) => op.base().get_pc(),
            Self::T32(op) => op.base().get_pc(),
        }
    }
}

/// When a conditional comparison (`CCMP` / `CCMN`) is made and what it does otherwise.
#[derive(Clone, Copy)]
pub struct CompareGuard {
    /// Whether the comparison is made (an I32 operand that is 0 or 1).
    pub made: OperandId,
    /// The inverse of [`made`](Self::made).
    pub skipped: OperandId,
    /// What the flags are set to if it is not.
    pub nzcv: u32,
}

/// ARM-specific extension of [``EmitterContext``].
///
/// Adds:
/// - Current decoded opcode (`curr_op`) and block index
/// - Comparison fusion (`mark_comparison` / `try_get_comparison_result`)
/// - IT-block state tracking (`AArch32` Thumb)
/// - QC flag sync for `AdvSimd` host intrinsics
#[allow(clippy::struct_excessive_bools)]
pub struct ArmEmitterContext {
    /// The base IR emitter.
    pub ctx: EmitterContext,

    /// The current decoded opcode being emitted.
    pub curr_op: Option<CurrOp>,

    /// The A64 opcode that directly follows [`curr_op`](Self::curr_op) in its
    /// block, if any.
    next_op: Option<OpCode>,
    /// Whether the previous instruction's emitter already did the work of the
    /// current `AESMC` / `AESIMC`.
    aes_mix_fused: bool,

    /// Entry address of the function being translated.
    pub entry_address: u64,

    /// Whether this is a high-code-quality compilation.
    pub high_cq: bool,

    /// Whether PTC (profiled translation cache) is active.
    pub has_ptc: bool,

    /// `AArch32` processor mode.
    pub mode: Aarch32Mode,

    /// Whether this is a single-step translation.
    pub is_single_step: bool,

    // -- Comparison fusion optimization --
    /// Opcode of the last comparison instruction.
    opt_op_last_compare: Option<CurrOp>,
    /// Opcode of the last flag-setting instruction.
    opt_op_last_flag_set: Option<CurrOp>,
    /// Saved N operand from last comparison.
    opt_cmp_temp_n: OperandId,
    /// Saved M operand from last comparison.
    opt_cmp_temp_m: OperandId,
    /// Set if the last comparison was conditional.
    opt_cmp_guard: Option<CompareGuard>,

    // -- IT block state (AArch32 Thumb) --
    if_then_block_state: Vec<Condition>,
    if_then_block_state_index: usize,

    // -- QC flag sync --
    pending_qc_flag_sync: bool,

    /// Whether the code a call in the current block returns to is the next block
    /// emitted, so the call can be made natively and continue there.
    call_continues: bool,

    // -- Labels cache (address -> label operand) --
    address_labels: Vec<(u64, OperandId)>,
}

impl ArmEmitterContext {
    /// Create a new ARM emitter context.
    #[must_use]
    pub fn new(
        entry_address: u64,
        high_cq: bool,
        has_ptc: bool,
        mode: Aarch32Mode,
        is_single_step: bool,
    ) -> Self {
        Self {
            ctx: EmitterContext::new(),
            curr_op: None,
            next_op: None,
            aes_mix_fused: false,
            entry_address,
            high_cq,
            has_ptc,
            mode,
            is_single_step,
            opt_op_last_compare: None,
            opt_op_last_flag_set: None,
            opt_cmp_temp_n: OperandId::NONE,
            opt_cmp_temp_m: OperandId::NONE,
            opt_cmp_guard: None,
            if_then_block_state: Vec::new(),
            if_then_block_state_index: 0,
            pending_qc_flag_sync: false,
            call_continues: false,
            address_labels: Vec::new(),
        }
    }

    /// Make `block[index]` the current opcode.
    pub fn set_curr_op_in_block(&mut self, block: &[OpCode], index: usize) {
        self.curr_op = Some(CurrOp::A64(block[index]));
        self.next_op = block.get(index + 1).copied();
    }

    /// For an `AESE` / `AESD` writing `Vd`: whether the next instruction is
    /// `mix Vd, Vd`, which it can then do as part of its own round. If so, the
    /// next instruction will emit nothing.
    pub fn try_fuse_aes_mix(&mut self, mix: InstName, rd: u32) -> bool {
        self.aes_mix_fused = self
            .next_op
            .is_some_and(|op| op.inst_name() == mix && op.simd_rd() == rd && op.simd_rn() == rd);
        self.aes_mix_fused
    }

    /// Whether the current `AESMC` / `AESIMC` was fused into the previous
    /// instruction. Clears the mark.
    pub const fn take_aes_mix_fused(&mut self) -> bool {
        std::mem::replace(&mut self.aes_mix_fused, false)
    }

    /// Set whether a call ending the current block may continue into the next one:
    /// that block must be emitted right after this one and start at the call's
    /// return address.
    pub const fn set_call_continues(&mut self, continues: bool) {
        self.call_continues = continues;
    }

    /// Whether a call ending the current block may continue into the next one.
    #[must_use]
    pub const fn call_continues(&self) -> bool {
        self.call_continues
    }

    /// Emit an exit to the guest address `value`. A64 function returns use
    /// [`emit_guest_return`](Self::emit_guest_return); every other exit (`BR`,
    /// fall-through, a stopped context, A32 returns) funnels through here.
    pub fn emit_function_return(&mut self, value: OperandId) {
        self.ctx.return_value(value);
    }

    /// Emit a guest function return (`RET`) to the guest address `value`.
    pub fn emit_guest_return(&mut self, value: OperandId) {
        self.ctx.guest_return(value);
    }

    /// Emit a native call to the guest function at `target`; what is emitted next
    /// runs once it returns to the guest address `return_address`.
    pub fn emit_guest_call(&mut self, target: OperandId, return_address: OperandId) {
        self.ctx.guest_call(target, return_address);
    }

    // -----------------------------------------------------------------------
    // Label management by guest address
    // -----------------------------------------------------------------------

    /// Get or create a label for a guest address.
    pub fn get_label(&mut self, address: u64) -> OperandId {
        if let Some(&(_, label)) = self.address_labels.iter().find(|(a, _)| *a == address) {
            return label;
        }
        let label = self.ctx.label();
        self.address_labels.push((address, label));
        label
    }

    /// The `(guest address, label)` pairs branch emitters have referenced. A
    /// branch to an address the decoder did not include leaves a label here that
    /// was never marked into a real block; the translator turns those into
    /// dispatcher-exit blocks.
    #[must_use]
    pub fn address_labels(&self) -> &[(u64, OperandId)] {
        &self.address_labels
    }

    // -----------------------------------------------------------------------
    // Comparison fusion
    // -----------------------------------------------------------------------

    /// Record that the current instruction is a comparison, saving operands
    /// for potential fusion with a subsequent branch.
    pub fn mark_comparison(&mut self, n: OperandId, m: OperandId) {
        self.opt_op_last_compare = self.curr_op;
        self.opt_cmp_temp_n = self.ctx.copy(n);
        self.opt_cmp_temp_m = self.ctx.copy(m);
        self.opt_cmp_guard = None;
    }

    /// Record that the current instruction is a comparison made only under `guard`.
    pub fn mark_conditional_comparison(&mut self, n: OperandId, m: OperandId, guard: CompareGuard) {
        self.mark_comparison(n, m);
        self.opt_cmp_guard = Some(guard);
    }

    /// The boolean `compared`, which is the result of a comparison under `guard`, or
    /// what `condition` is for the flags set instead if that was not made.
    pub fn guarded_comparison_result(
        &mut self,
        guard: CompareGuard,
        condition: Condition,
        compared: OperandId,
    ) -> OperandId {
        if condition.holds(guard.nzcv) {
            self.ctx.bitwise_or(guard.skipped, compared)
        } else {
            self.ctx.bitwise_and(guard.made, compared)
        }
    }

    /// Record that a flag was set, potentially invalidating comparison fusion.
    pub fn mark_flag_set(&mut self, state_flag: PState) {
        if state_flag >= PState::VFlag {
            self.opt_op_last_flag_set = self.curr_op;
        }
    }

    /// Reset per-block comparison and IT-block state (called when switching blocks).
    pub fn reset_block_state(&mut self) {
        self.opt_op_last_compare = None;
        self.opt_op_last_flag_set = None;
        self.if_then_block_state.clear();
        self.if_then_block_state_index = 0;
    }

    /// Try to fuse a preceding comparison with a condition check.
    ///
    /// Returns `Some(operand)` with the boolean result if fusion is possible,
    /// or `None` if the flags have been clobbered or conditions don't match.
    pub fn try_get_comparison_result(&mut self, condition: Condition) -> Option<OperandId> {
        let result = self.try_get_unguarded_comparison_result(condition)?;
        Some(self.opt_cmp_guard.map_or(result, |guard| {
            self.guarded_comparison_result(guard, condition, result)
        }))
    }

    /// The result of the preceding comparison for `condition`, given that it was made.
    fn try_get_unguarded_comparison_result(&mut self, condition: Condition) -> Option<OperandId> {
        let last_cmp = self.opt_op_last_compare.as_ref()?;
        let last_flag = self.opt_op_last_flag_set.as_ref()?;

        // Only valid if the same instruction did the compare and the flag set.
        if !opcodes_same(last_cmp, last_flag) {
            return None;
        }

        let n = self.opt_cmp_temp_n;
        let m = self.opt_cmp_temp_m;

        let cmp_name = last_cmp.inst_name();

        if matches!(cmp_name, InstName::Subs | InstName::Ccmp) {
            return match condition {
                Condition::Eq => Some(self.ctx.i_compare_equal(n, m)),
                Condition::Ne => Some(self.ctx.i_compare_not_equal(n, m)),
                Condition::GeUn => Some(self.ctx.i_compare_greater_or_equal_ui(n, m)),
                Condition::LtUn => Some(self.ctx.i_compare_less_ui(n, m)),
                Condition::GtUn => Some(self.ctx.i_compare_greater_ui(n, m)),
                Condition::LeUn => Some(self.ctx.i_compare_less_or_equal_ui(n, m)),
                Condition::Ge => Some(self.ctx.i_compare_greater_or_equal(n, m)),
                Condition::Lt => Some(self.ctx.i_compare_less(n, m)),
                Condition::Gt => Some(self.ctx.i_compare_greater(n, m)),
                Condition::Le => Some(self.ctx.i_compare_less_or_equal(n, m)),
                _ => None,
            };
        }

        if matches!(cmp_name, InstName::Adds | InstName::Ccmn) {
            // CMN - only signed conditions are valid (carry differs for add vs sub).
            // Also only immediate variants are safe (can't negate INT_MIN).
            if let Some(imm) = last_cmp.immediate_value() {
                let neg_m = if last_cmp.is_32bit() {
                    #[allow(clippy::cast_possible_truncation)]
                    let neg = (-imm) as i32;
                    self.ctx.const_i32(neg)
                } else {
                    self.ctx.const_i64(-imm)
                };

                return match condition {
                    Condition::Eq => Some(self.ctx.i_compare_equal(n, neg_m)),
                    Condition::Ne => Some(self.ctx.i_compare_not_equal(n, neg_m)),
                    Condition::Ge => Some(self.ctx.i_compare_greater_or_equal(n, neg_m)),
                    Condition::Lt => Some(self.ctx.i_compare_less(n, neg_m)),
                    Condition::Gt => Some(self.ctx.i_compare_greater(n, neg_m)),
                    Condition::Le => Some(self.ctx.i_compare_less_or_equal(n, neg_m)),
                    _ => None,
                };
            }
        }

        None
    }

    // -----------------------------------------------------------------------
    // IT block (AArch32 Thumb)
    // -----------------------------------------------------------------------

    /// Whether execution is currently inside an IT block.
    #[must_use]
    pub fn is_in_if_then_block(&self) -> bool {
        self.if_then_block_state_index < self.if_then_block_state.len()
    }

    /// The current condition within the IT block.
    ///
    /// # Panics
    ///
    /// Panics if not in an IT block.
    #[must_use]
    pub fn current_if_then_block_cond(&self) -> Condition {
        self.if_then_block_state[self.if_then_block_state_index]
    }

    /// Set the IT block condition sequence.
    pub fn set_if_then_block_state(&mut self, state: Vec<Condition>) {
        self.if_then_block_state = state;
        self.if_then_block_state_index = 0;
    }

    /// Advance to the next condition in the IT block.
    pub fn advance_if_then_block_state(&mut self) {
        if self.is_in_if_then_block() {
            self.if_then_block_state_index += 1;
        }
    }

    // -----------------------------------------------------------------------
    // QC flag synchronization
    // -----------------------------------------------------------------------

    /// Mark that a QC flag sync is pending.
    pub const fn set_pending_qc_flag_sync(&mut self) {
        self.pending_qc_flag_sync = true;
    }

    /// Synchronize the QC flag if a sync is pending.
    ///
    /// On ARM64 hosts with `AdvSimd`, this reads FPSR and updates the QC flag.
    /// On other hosts, this is a no-op.
    pub fn sync_qc_flag(&mut self, use_adv_simd: bool) {
        if self.pending_qc_flag_sync {
            if use_adv_simd {
                let fpsr = self.ctx.add_intrinsic_int(Intrinsic::ARM64_MRS_FPSR, &[]);
                let qc_flag_mask = self.ctx.const_i32(1 << 27); // FPSR.Qc
                let masked = self.ctx.bitwise_and(fpsr, qc_flag_mask);

                let qc_clear_label = self.ctx.label();
                self.ctx
                    .branch_if_false(qc_clear_label, masked, BasicBlockFrequency::Default);

                let zero = self.ctx.const_i32(0);
                self.ctx
                    .add_intrinsic_no_ret(Intrinsic::ARM64_MSR_FPSR, &[zero]);

                // Set FpState::QcFlag to 1.
                let one = self.ctx.const_i32(1);
                let qc_reg = self.ctx.register(
                    FpState::QcFlag as i32,
                    crate::intermediate_repr::RegisterType::FpFlag,
                    OperandType::I32,
                );
                self.ctx.copy_to(qc_reg, one);

                self.ctx
                    .mark_label(qc_clear_label, BasicBlockFrequency::Default);
            }

            self.pending_qc_flag_sync = false;
        }
    }

    /// Clear the QC flag if `AdvSimd` is in use.
    pub fn clear_qc_flag(&mut self, use_adv_simd: bool) {
        if use_adv_simd {
            let zero = self.ctx.const_i32(0);
            self.ctx
                .add_intrinsic_no_ret(Intrinsic::ARM64_MSR_FPSR, &[zero]);
        }
    }

    /// Clear QC flag only if it was modified (pending sync).
    pub fn clear_qc_flag_if_modified(&mut self, use_adv_simd: bool) {
        if self.pending_qc_flag_sync && use_adv_simd {
            let zero = self.ctx.const_i32(0);
            self.ctx
                .add_intrinsic_no_ret(Intrinsic::ARM64_MSR_FPSR, &[zero]);
        }
    }
}

/// Compare two opcodes by address/instruction identity (pointer equality in C#).
fn opcodes_same(a: &CurrOp, b: &CurrOp) -> bool {
    // In C#, this was reference equality of the OpCode object.
    // We compare by address + instruction name as a structural equivalent.
    a.address() == b.address() && a.inst_name() == b.inst_name()
}
