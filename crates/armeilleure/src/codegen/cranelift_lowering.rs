// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! Shared Cranelift IR lowering for all architecture backends.
//!
//! This module contains the architecture-independent logic that translates
//! the `ARMeilleure` IR (`ControlFlowGraph`) into Cranelift IR and compiles
//! it to machine code. The `x86_64` and ARM64 backends provide thin wrappers
//! that select the appropriate Cranelift ISA and delegate here.

use std::sync::{Arc, OnceLock};

use cranelift_codegen::Context;
use cranelift_codegen::ir::condcodes::{FloatCC, IntCC};
use cranelift_codegen::ir::types;
use cranelift_codegen::ir::{
    AbiParam, AtomicRmwOp as ClAtomicRmwOp, BlockArg, Endianness, InstBuilder, InstructionData,
    MemFlags, Opcode, StackSlotData, StackSlotKind, Value,
};
use cranelift_codegen::isa::TargetIsa;
use cranelift_frontend::{FunctionBuilder, FunctionBuilderContext, Variable};

use crate::codegen::compiled_function::CompiledFunction;
use crate::codegen::intrinsic_helpers;
use crate::codegen::linking::RelocInfo;
use crate::codegen::unwinding::UnwindInfo;
use crate::intermediate_repr::{
    AtomicRmwOp, BasicBlockId, Comparison, Instruction, Intrinsic, OperandId, OperandKind,
    OperandType, OperationId, Register, RegisterType,
};
use crate::state::{NativeContext, PState};
use crate::translation::{CompilerContext, CompilerOptions};

/// Cached `LOWER_TRACE` environment flag (avoids per-instruction `getenv`).
static LOWER_TRACE: OnceLock<bool> = OnceLock::new();

fn lower_trace_enabled() -> bool {
    *LOWER_TRACE.get_or_init(|| std::env::var_os("LOWER_TRACE").is_some())
}

// ---------------------------------------------------------------------------
// Error type
// ---------------------------------------------------------------------------

/// Errors that can occur during code generation.
#[derive(Debug, thiserror::Error)]
pub enum CodeGenError {
    /// Cranelift compilation failed.
    #[error("cranelift compilation failed: {0}")]
    Cranelift(String),
    /// Cranelift ISA builder error.
    #[error("cranelift ISA lookup failed: {0}")]
    IsaLookup(String),
    /// Cranelift settings error.
    #[error("cranelift settings error: {0}")]
    Settings(#[from] cranelift_codegen::settings::SetError),
    /// Unsupported IR instruction encountered.
    #[error("unsupported instruction: {0:?}")]
    UnsupportedInstruction(Instruction),
    /// Unsupported IR intrinsic encountered.
    #[error("unsupported intrinsic: {0:?}")]
    UnsupportedIntrinsic(Intrinsic),
    /// Operand type mismatch or missing operand.
    #[error("invalid operand: {0}")]
    InvalidOperand(String),
}

// ---------------------------------------------------------------------------
// Type mapping
// ---------------------------------------------------------------------------

/// Map an `ARMeilleure` [`OperandType`] to a Cranelift IR type.
pub(crate) const fn to_cl_type(ty: OperandType) -> cranelift_codegen::ir::Type {
    match ty {
        OperandType::I32 => types::I32,
        OperandType::I64 => types::I64,
        OperandType::FP32 => types::F32,
        OperandType::FP64 => types::F64,
        OperandType::V128 => types::I8X16,
        OperandType::None => types::I64, // fallback for void/unknown
    }
}

/// The Cranelift SIMD vector type whose lane width matches scalar `ty`, used to
/// reinterpret the `I8X16` register representation for lane operations: `I32` ->
/// `I32X4`, `I64` -> `I64X2`, `FP32` -> `F32X4`, `FP64` -> `F64X2`.
const fn laned_type(ty: OperandType) -> cranelift_codegen::ir::Type {
    match ty {
        OperandType::I32 => types::I32X4,
        OperandType::I64 => types::I64X2,
        OperandType::FP32 => types::F32X4,
        OperandType::FP64 => types::F64X2,
        OperandType::V128 | OperandType::None => types::I8X16,
    }
}

/// Reinterpret a vector value as another same-size vector type. The guest's
/// V128 register is held as `I8X16`; lane operations bit-cast it to the lane
/// width they need (and back) with little-endian lane order, matching `AArch64`
/// (`V.D[0]`/`V.S[0]` are the low bytes) on a little-endian host.
fn vec_bitcast(
    builder: &mut FunctionBuilder,
    to: cranelift_codegen::ir::Type,
    value: Value,
) -> Value {
    if builder.func.dfg.value_type(value) == to {
        return value;
    }
    let flags = MemFlags::new().with_endianness(Endianness::Little);
    builder.ins().bitcast(to, flags, value)
}

/// Read lane 0 of `vec` as the scalar lane type of `laned_ty` (`F32X4`/`F64X2`).
///
/// A float lane 0 is the low bits of the vector register itself, so this costs
/// no instruction. When `vec` was just built by writing lane 0, the written
/// scalar is returned directly and the enclosing insert usually becomes dead.
fn extract_float_lane0(
    builder: &mut FunctionBuilder,
    laned_ty: cranelift_codegen::ir::Type,
    vec: Value,
) -> Value {
    let dfg = &builder.func.dfg;
    let mut source = dfg.resolve_aliases(vec);
    while let Some(inst) = dfg.value_def(source).inst() {
        let data = &dfg.insts[inst];
        match (data.opcode(), data) {
            // Same-size vector reinterpretation: lane 0 stays the low bits.
            (Opcode::Bitcast, InstructionData::LoadNoOffset { arg, .. }) => {
                source = dfg.resolve_aliases(*arg);
            }
            (Opcode::Insertlane, InstructionData::TernaryImm8 { args, imm: 0, .. }) => {
                let scalar = dfg.resolve_aliases(args[1]);
                if dfg.value_type(scalar) == laned_ty.lane_type() {
                    return scalar;
                }
                break;
            }
            _ => break,
        }
    }

    let laned = vec_bitcast(builder, laned_ty, vec);
    builder.ins().extractlane(laned, 0u8)
}

/// Rebuild `vec` (in the guest `I8X16` form) from its lane 0 alone, zeroing every
/// other lane. `laned_ty` is a float vector type whatever the data is: the lane
/// is only copied, and float lanes never leave the vector register file, whereas
/// integer lanes would round-trip through a general register.
fn keep_lane0(
    builder: &mut FunctionBuilder,
    laned_ty: cranelift_codegen::ir::Type,
    vec: Value,
) -> Value {
    let lane0 = extract_float_lane0(builder, laned_ty, vec);
    let zeroed = builder.ins().scalar_to_vector(laned_ty, lane0);
    vec_bitcast(builder, types::I8X16, zeroed)
}

/// Map a [`Comparison`] to a Cranelift integer condition code.
pub(crate) const fn to_int_cc(cmp: Comparison) -> IntCC {
    match cmp {
        Comparison::Equal => IntCC::Equal,
        Comparison::NotEqual => IntCC::NotEqual,
        Comparison::Greater => IntCC::SignedGreaterThan,
        Comparison::LessOrEqual => IntCC::SignedLessThanOrEqual,
        Comparison::GreaterUi => IntCC::UnsignedGreaterThan,
        Comparison::LessOrEqualUi => IntCC::UnsignedLessThanOrEqual,
        Comparison::GreaterOrEqual => IntCC::SignedGreaterThanOrEqual,
        Comparison::Less => IntCC::SignedLessThan,
        Comparison::GreaterOrEqualUi => IntCC::UnsignedGreaterThanOrEqual,
        Comparison::LessUi => IntCC::UnsignedLessThan,
    }
}

/// Map a [`Comparison`] to a Cranelift float condition code.
pub(crate) const fn to_float_cc(cmp: Comparison) -> FloatCC {
    match cmp {
        Comparison::Equal => FloatCC::Equal,
        Comparison::NotEqual => FloatCC::NotEqual,
        Comparison::Greater => FloatCC::GreaterThan,
        Comparison::LessOrEqual => FloatCC::LessThanOrEqual,
        Comparison::GreaterOrEqual => FloatCC::GreaterThanOrEqual,
        Comparison::Less => FloatCC::LessThan,
        // Unsigned comparisons map to ordered comparisons for floats.
        Comparison::GreaterUi => FloatCC::GreaterThan,
        Comparison::LessOrEqualUi => FloatCC::LessThanOrEqual,
        Comparison::GreaterOrEqualUi => FloatCC::GreaterThanOrEqual,
        Comparison::LessUi => FloatCC::LessThan,
    }
}

/// Convert an i32 constant to a [`Comparison`] enum variant.
pub(crate) const fn comparison_from_i32(val: i32) -> Comparison {
    match val {
        0 => Comparison::Equal,
        1 => Comparison::NotEqual,
        2 => Comparison::Greater,
        3 => Comparison::LessOrEqual,
        4 => Comparison::GreaterUi,
        5 => Comparison::LessOrEqualUi,
        6 => Comparison::GreaterOrEqual,
        7 => Comparison::Less,
        8 => Comparison::GreaterOrEqualUi,
        9 => Comparison::LessUi,
        _ => Comparison::Equal, // fallback
    }
}

// ---------------------------------------------------------------------------
// Code generation state
// ---------------------------------------------------------------------------

/// Total guest register slots across Integer (32), Vector (32), Flag (32), `FpFlag` (32).
const TOTAL_GUEST_REG_SLOTS: usize = 128;
/// Bitmask covering all 128 guest register slots (Integer, Vector, Flag, `FpFlag`).
const ALL_GUEST_REG_SLOTS: u128 = u128::MAX;
/// Bitmask covering only Integer (0..32) and Vector (32..64) slots, excluding
/// Flag (64..96) and `FpFlag` (96..128) slots.
const INT_VEC_REG_SLOTS: u128 = (1u128 << 64) - 1;
/// Bitmask covering the condition flags N, Z, C and V.
const NZCV_REG_SLOTS: u128 = 0b1111 << (RegisterType::Flag as u32 * 32 + PState::VFlag as u32);

/// Maximum CFG block count for promoting guest registers during Tier-0 (`opt_level = none`)
/// compilation; Tier-1 (`OPTIMIZE`) promotes unconditionally. Cranelift's SSA
/// construction is linear in the function size and single-block `LocalVariable`s
/// bypass it entirely, so promoting mid-sized functions keeps Tier-0 compiles
/// fast while cutting cold/warm memory traffic drastically.
const TIER0_PROMOTE_MAX_BLOCKS: usize = 32;

/// Sentinel block index in `CodeGenState::local_def_block` meaning "undefined".
const DEF_BLOCK_NONE: u32 = u32::MAX;
/// Sentinel block index meaning "defined in `param_block` (dominates all blocks)".
const DEF_BLOCK_PARAM: u32 = u32::MAX - 1;
/// Sentinel block index meaning "must use a Cranelift SSA `Variable`".
const DEF_BLOCK_NEEDS_VAR: u32 = u32::MAX - 2;

/// A guest architectural register promoted to a Cranelift SSA `Variable`.
#[derive(Clone, Copy)]
struct PromotedReg {
    var: Variable,
    cl_ty: cranelift_codegen::ir::Type,
    offset: i32,
}

/// Map a guest [`Register`] into `0..TOTAL_GUEST_REG_SLOTS`.
fn guest_reg_slot(reg: Register) -> Option<usize> {
    let idx = usize::try_from(reg.index()).ok()?;
    if idx >= 32 {
        return None;
    }
    Some((reg.reg_type() as usize) * 32 + idx)
}

/// Reconstruct a guest [`Register`] from its flat slot index.
const fn register_from_slot(slot: usize) -> Register {
    let reg_type = match slot / 32 {
        0 => RegisterType::Integer,
        1 => RegisterType::Vector,
        2 => RegisterType::Flag,
        _ => RegisterType::FpFlag,
    };
    #[allow(clippy::cast_possible_truncation, clippy::cast_possible_wrap)]
    Register::new((slot % 32) as i32, reg_type)
}

/// Transient state for a single function compilation (reused across compiles
/// via a thread-local scratch container).
#[allow(clippy::struct_excessive_bools)]
struct CodeGenState {
    /// Dense map from `BasicBlockId::index()` to Cranelift `Block`.
    block_map: Vec<Option<cranelift_codegen::ir::Block>>,
    /// Dense map from `OperandId::index()` (local variables) to Cranelift `Variable`.
    var_map: Vec<Option<Variable>>,
    /// Dense map from `OperandId::index()` to cached Cranelift `Value`.
    value_cache: Vec<Option<Value>>,
    /// Per-`OperandId` single-def/same-block tracker (`DEF_BLOCK_NONE`,
    /// `DEF_BLOCK_PARAM`, `DEF_BLOCK_NEEDS_VAR`, or the single defining `BasicBlockId`).
    local_def_block: Vec<u32>,
    /// Promoted guest architectural registers indexed by [`guest_reg_slot`].
    promoted_regs: [Option<PromotedReg>; TOTAL_GUEST_REG_SLOTS],
    /// Compact list of all promoted register slot indices.
    promoted_indices: Vec<u8>,
    /// The registers each flush point transfers, in lowering order.
    sync_points: Vec<SyncPoint>,
    /// Index into `sync_points` of the next one to be lowered.
    next_sync_point: usize,
    /// Guest CPU-context pointer (the function's first argument), if any.
    ctx_ptr: Option<Value>,
    /// Hoisted immutable `NativeContext.memory_base` SSA value loaded once in `param_block`.
    memory_base: Option<Value>,
    /// Hoisted immutable `NativeContext.fast_table_ptr` SSA value loaded once in `param_block`.
    fast_table_ptr: Option<Value>,
    /// Hoisted immutable `NativeContext.fast_table_base` SSA value loaded once in `param_block`.
    fast_table_base: Option<Value>,
    /// Hoisted immutable `NativeContext.fast_table_len` SSA value loaded once in `param_block`.
    fast_table_len: Option<Value>,
    /// Precomputed fast-table anchor `(anchor_pc, anchor_rel, anchor_slot_ptr)` in `param_block`
    /// for folding constant slot offsets on direct `BL #imm` / `B #imm` targets.
    fast_table_anchor: Option<(u64, Value, Value)>,
    /// Cached imported `CallConv::Tail` signature for direct JIT-to-JIT chaining.
    tail_sig: Option<cranelift_codegen::ir::SigRef>,
    /// Cached imported host `extern "C"` signature for `check_synchronization(*mut u8) -> u32`.
    check_sync_sig: Option<cranelift_codegen::ir::SigRef>,
    /// Cached imported host `extern "C"` signature for `resolve_jit_target(u64) -> u64`.
    resolve_target_sig: Option<cranelift_codegen::ir::SigRef>,
    /// Cached imported host `extern "C"` signatures of the FP-mode switch helpers,
    /// without and with the context pointer argument.
    fp_mode_sigs: [Option<cranelift_codegen::ir::SigRef>; 2],
    /// Shared exit out of the host function, taking the guest address to resume
    /// at. Every caller hands that address on until it reaches the dispatcher.
    exit_block: Option<cranelift_codegen::ir::Block>,
    /// Shared tail chain for guest returns that no native call is waiting for,
    /// taking the guest return address.
    return_chain_block: Option<cranelift_codegen::ir::Block>,
    /// Dedicated Cranelift entry block holding the function parameters.
    param_block: Option<cranelift_codegen::ir::Block>,
    /// Reusable 16-byte stack slots for sequential `V128` helper/soft-fallback
    /// calls (`[0]` = `sret`/out, `[1..]` = `V128` arguments). Reusing these
    /// prevents SIMD-heavy Tier-1 functions from allocating multi-KiB dead
    /// stack frames (which blow past Windows' 4 KiB guard page).
    v128_call_slots: Vec<cranelift_codegen::ir::StackSlot>,
    /// Host `extern "C"` calling convention for Rust helper / SVC callbacks
    /// (`WindowsFastcall` on Windows x64, `SystemV` on Unix x64, etc.), distinct
    /// from the guest JIT entry point calling convention (`SystemV` on x64).
    host_call_conv: cranelift_codegen::isa::CallConv,
    /// Whether the target ISA executes CLIF `fma` natively. Without it Cranelift
    /// lowers `fma` to a libcall, whose relocation this JIT discards, so emitting
    /// one would jump to an unresolved address.
    has_native_fma: bool,
    /// Whether the target ISA rounds floats to integral values natively (`x86_64`
    /// with SSE4.1). Without it `ceil`/`floor`/`nearest` become libcalls, which this
    /// JIT cannot link (see `has_native_fma`).
    has_round: bool,
    /// Whether the target ISA implements CLIF `x86_pshufb` (`x86_64` with SSSE3).
    has_x86_pshufb: bool,
    /// Whether the function runs in the guest FP mode, which is entered and left at
    /// the edges of the function and around its guest calls
    /// ([`CompilerOptions::NEEDS_FP_SYNC`] on an `x86_64` host).
    needs_fp_sync: bool,
}

impl CodeGenState {
    fn new() -> Self {
        Self {
            block_map: Vec::new(),
            var_map: Vec::new(),
            value_cache: Vec::new(),
            local_def_block: Vec::new(),
            promoted_regs: [None; TOTAL_GUEST_REG_SLOTS],
            promoted_indices: Vec::with_capacity(32),
            sync_points: Vec::new(),
            next_sync_point: 0,
            ctx_ptr: None,
            memory_base: None,
            fast_table_ptr: None,
            fast_table_base: None,
            fast_table_len: None,
            fast_table_anchor: None,
            tail_sig: None,
            check_sync_sig: None,
            resolve_target_sig: None,
            fp_mode_sigs: [None; 2],
            exit_block: None,
            return_chain_block: None,
            param_block: None,
            v128_call_slots: Vec::with_capacity(4),
            host_call_conv: cranelift_codegen::isa::CallConv::SystemV,
            has_native_fma: false,
            has_round: false,
            has_x86_pshufb: false,
            needs_fp_sync: false,
        }
    }

    /// Clear transient entries while preserving heap allocations for reuse.
    fn reset(&mut self) {
        self.block_map.clear();
        self.var_map.clear();
        self.value_cache.clear();
        self.local_def_block.clear();
        for &slot in &self.promoted_indices {
            self.promoted_regs[usize::from(slot)] = None;
        }
        self.promoted_indices.clear();
        self.sync_points.clear();
        self.next_sync_point = 0;
        self.ctx_ptr = None;
        self.memory_base = None;
        self.fast_table_ptr = None;
        self.fast_table_base = None;
        self.fast_table_len = None;
        self.fast_table_anchor = None;
        self.tail_sig = None;
        self.check_sync_sig = None;
        self.resolve_target_sig = None;
        self.fp_mode_sigs = [None; 2];
        self.exit_block = None;
        self.return_chain_block = None;
        self.param_block = None;
        self.v128_call_slots.clear();
    }

    /// The registers that `op_id`, the next flush point in lowering order, transfers.
    fn take_sync_point(&mut self, op_id: OperationId) -> SyncPoint {
        let point = self.sync_points[self.next_sync_point];
        assert_eq!(
            point.op, op_id,
            "flush points are lowered in the order they were analyzed"
        );
        self.next_sync_point += 1;
        point
    }

    /// The promoted guest registers among `slots`.
    fn promoted_in(&self, slots: u128) -> impl Iterator<Item = PromotedReg> {
        self.promoted_indices
            .iter()
            .filter(move |&&slot| slots & (1u128 << slot) != 0)
            .filter_map(|&slot| self.promoted_regs[usize::from(slot)])
    }

    /// The shared [`exit_block`](Self::exit_block), created on first use and
    /// filled in by [`emit_shared_blocks`].
    fn get_or_create_exit_block(
        &mut self,
        builder: &mut FunctionBuilder,
    ) -> cranelift_codegen::ir::Block {
        *self.exit_block.get_or_insert_with(|| {
            let block = builder.create_block();
            builder.append_block_param(block, types::I64);
            builder.set_cold_block(block);
            block
        })
    }

    /// The shared [`return_chain_block`](Self::return_chain_block), created on
    /// first use and filled in by [`emit_shared_blocks`].
    fn get_or_create_return_chain_block(
        &mut self,
        builder: &mut FunctionBuilder,
    ) -> cranelift_codegen::ir::Block {
        *self.return_chain_block.get_or_insert_with(|| {
            let block = builder.create_block();
            builder.append_block_param(block, types::I64);
            block
        })
    }

    /// Returns whether `LocalVariable` `operand_id` is single-def and strictly
    /// block-local (or defined in `param_block`) so it can bypass Cranelift SSA
    /// `Variable` allocation via `value_cache`.
    #[inline]
    fn is_direct_local(&self, idx: u32) -> bool {
        let tag = self
            .local_def_block
            .get(idx as usize)
            .copied()
            .unwrap_or(DEF_BLOCK_NEEDS_VAR);
        tag != DEF_BLOCK_NONE && tag != DEF_BLOCK_NEEDS_VAR
    }

    /// Import (once per function) the `CallConv::Tail` guest signature
    /// `fn(*mut u8) -> u64` for zero-stack-growth direct JIT chaining.
    fn get_or_import_tail_sig(
        &mut self,
        builder: &mut FunctionBuilder,
    ) -> cranelift_codegen::ir::SigRef {
        if let Some(sig_ref) = self.tail_sig {
            return sig_ref;
        }
        let mut sig = cranelift_codegen::ir::Signature::new(cranelift_codegen::isa::CallConv::Tail);
        sig.params.push(AbiParam::new(types::I64));
        sig.returns.push(AbiParam::new(types::I64));
        let sig_ref = builder.import_signature(sig);
        self.tail_sig = Some(sig_ref);
        sig_ref
    }

    /// Import (once per function) the host `extern "C"` signature for
    /// `check_synchronization(ctx_ptr: *mut u8) -> u32`.
    fn get_or_import_check_sync_sig(
        &mut self,
        builder: &mut FunctionBuilder,
    ) -> cranelift_codegen::ir::SigRef {
        if let Some(sig_ref) = self.check_sync_sig {
            return sig_ref;
        }
        let mut sig = cranelift_codegen::ir::Signature::new(self.host_call_conv);
        sig.params.push(AbiParam::new(types::I64));
        sig.returns.push(AbiParam::new(types::I32));
        let sig_ref = builder.import_signature(sig);
        self.check_sync_sig = Some(sig_ref);
        sig_ref
    }

    /// Import (once per function) the host `extern "C"` signature for
    /// `resolve_jit_target(target_pc: u64) -> u64`.
    fn get_or_import_resolve_target_sig(
        &mut self,
        builder: &mut FunctionBuilder,
    ) -> cranelift_codegen::ir::SigRef {
        if let Some(sig_ref) = self.resolve_target_sig {
            return sig_ref;
        }
        let mut sig = cranelift_codegen::ir::Signature::new(self.host_call_conv);
        sig.params.push(AbiParam::new(types::I64));
        sig.returns.push(AbiParam::new(types::I64));
        let sig_ref = builder.import_signature(sig);
        self.resolve_target_sig = Some(sig_ref);
        sig_ref
    }

    /// Import (once per function) the host `extern "C"` signature of an FP-mode
    /// switch helper, which returns nothing and takes the context pointer if
    /// `takes_ctx`.
    #[cfg(target_arch = "x86_64")]
    fn get_or_import_fp_mode_sig(
        &mut self,
        builder: &mut FunctionBuilder,
        takes_ctx: bool,
    ) -> cranelift_codegen::ir::SigRef {
        let call_conv = self.host_call_conv;
        *self.fp_mode_sigs[usize::from(takes_ctx)].get_or_insert_with(|| {
            let mut sig = cranelift_codegen::ir::Signature::new(call_conv);
            if takes_ctx {
                sig.params.push(AbiParam::new(types::I64));
            }
            builder.import_signature(sig)
        })
    }

    /// Returns a reusable 16-byte aligned stack slot at `index` for the
    /// current function's `V128` helper / Win64 `sret`+by-ptr call arguments.
    fn get_v128_call_slot(
        &mut self,
        index: usize,
        builder: &mut FunctionBuilder,
    ) -> cranelift_codegen::ir::StackSlot {
        while self.v128_call_slots.len() <= index {
            let slot = builder.create_sized_stack_slot(StackSlotData::new(
                StackSlotKind::ExplicitSlot,
                16,
                4,
            ));
            self.v128_call_slots.push(slot);
        }
        self.v128_call_slots[index]
    }

    fn set_block(&mut self, idx: u32, block: cranelift_codegen::ir::Block) {
        let i = idx as usize;
        if i >= self.block_map.len() {
            self.block_map.resize(i + 1, None);
        }
        self.block_map[i] = Some(block);
    }

    fn get_block(&self, idx: u32) -> Option<cranelift_codegen::ir::Block> {
        self.block_map.get(idx as usize).copied().flatten()
    }

    fn set_cached_value(&mut self, idx: u32, val: Value) {
        let i = idx as usize;
        if i >= self.value_cache.len() {
            self.value_cache.resize(i + 1, None);
        }
        self.value_cache[i] = Some(val);
    }

    fn get_cached_value(&self, idx: u32) -> Option<Value> {
        self.value_cache.get(idx as usize).copied().flatten()
    }

    /// Get or create a Cranelift Variable for the given local variable operand.
    fn get_or_create_var(
        &mut self,
        operand_id: OperandId,
        ty: cranelift_codegen::ir::Type,
        builder: &mut FunctionBuilder,
    ) -> Variable {
        let i = operand_id.index() as usize;
        if let Some(Some(var)) = self.var_map.get(i) {
            return *var;
        }
        let var = builder.declare_var(ty);
        if i >= self.var_map.len() {
            self.var_map.resize(i + 1, None);
        }
        self.var_map[i] = Some(var);
        var
    }
}

/// Thread-local reusable Cranelift compilation scratch buffers.
struct CompileScratch {
    builder_ctx: FunctionBuilderContext,
    /// Whether `builder_ctx` holds leftovers of a function whose lowering failed
    /// or panicked; only `FunctionBuilder::finalize` clears it for reuse.
    builder_ctx_in_use: bool,
    cl_ctx: Context,
    state: CodeGenState,
}

thread_local! {
    static COMPILE_SCRATCH: std::cell::RefCell<CompileScratch> = std::cell::RefCell::new(CompileScratch {
        builder_ctx: FunctionBuilderContext::new(),
        builder_ctx_in_use: false,
        cl_ctx: Context::new(),
        state: CodeGenState::new(),
    });
}

// ---------------------------------------------------------------------------
// Public entry point
// ---------------------------------------------------------------------------

/// Compile the IR in `cctx` using the given Cranelift ISA.
///
/// This is the shared backend used by both `x86_64` and ARM64 code generators.
///
/// # Errors
///
/// Returns [`CodeGenError`] if compilation fails.
// Takes the target ISA by value: callers hand it to the compiler for the
// duration of this compilation.
#[allow(clippy::needless_pass_by_value)]
pub fn compile_with_isa(
    cctx: &CompilerContext,
    isa: Arc<dyn TargetIsa>,
) -> Result<CompiledFunction, CodeGenError> {
    // -- 1. Build function signature -----------------------------------------
    // On x86_64, Cranelift's `CallConv::Tail` matches `extern "sysv64"` for
    // `fn(*mut u8) -> u64` (arg0 in `rdi`, retval in `rax`, identical SystemV
    // callee-saved regs, 0 stack args) while enabling true zero-stack-growth
    // `return_call_indirect` (`jmp rax`) JIT-to-JIT tail-call chaining.
    let call_conv =
        if cctx.options.contains(CompilerOptions::GUEST_ABI) && cfg!(target_arch = "x86_64") {
            cranelift_codegen::isa::CallConv::Tail
        } else {
            isa.default_call_conv()
        };
    let mut sig = cranelift_codegen::ir::Signature::new(call_conv);

    for &arg_ty in &cctx.func_arg_types {
        sig.params.push(AbiParam::new(to_cl_type(arg_ty)));
    }
    if cctx.func_return_type != OperandType::None {
        sig.returns
            .push(AbiParam::new(to_cl_type(cctx.func_return_type)));
    }

    // -- 2-5. Lower and compile reusing thread-local Cranelift buffers -------
    COMPILE_SCRATCH.with(|cell| {
        let mut scratch = cell.borrow_mut();
        let CompileScratch {
            builder_ctx,
            builder_ctx_in_use,
            cl_ctx,
            state,
        } = &mut *scratch;

        if std::mem::replace(builder_ctx_in_use, true) {
            *builder_ctx = FunctionBuilderContext::new();
        }
        cl_ctx.clear();
        cl_ctx.func.signature = sig;
        state.reset();
        state.host_call_conv = isa.default_call_conv();
        state.has_native_fma = isa.has_native_fma();
        state.has_round = isa.has_round();
        state.has_x86_pshufb = isa.has_x86_pshufb_lowering();
        state.needs_fp_sync =
            cfg!(target_arch = "x86_64") && cctx.options.contains(CompilerOptions::NEEDS_FP_SYNC);

        {
            let mut builder = FunctionBuilder::new(&mut cl_ctx.func, builder_ctx);
            create_blocks(cctx, &mut builder, state);
            lower_cfg(cctx, &mut builder, state)?;
            builder.finalize();
        }
        *builder_ctx_in_use = false;

        let compiled = cl_ctx
            .compile(
                &*isa,
                &mut cranelift_codegen::control::ControlPlane::default(),
            )
            .map_err(|e| CodeGenError::Cranelift(format!("{e:?}")))?;

        let code = compiled.code_buffer().to_vec();

        Ok(CompiledFunction::new(
            code,
            UnwindInfo::default(),
            RelocInfo::default(),
        ))
    })
}

// ---------------------------------------------------------------------------
// Block creation
// ---------------------------------------------------------------------------

/// Create a Cranelift block for each live block in the CFG.
fn create_blocks(cctx: &CompilerContext, builder: &mut FunctionBuilder, state: &mut CodeGenState) {
    let cfg = &cctx.cfg;

    // Dedicated entry block carrying the function parameters; it jumps to the
    // CFG entry. This keeps the CFG entry branch-targetable (loop back-edges).
    let param_block = builder.create_block();
    builder.append_block_params_for_function_params(param_block);
    state.param_block = Some(param_block);

    let mut block_id = cfg.blocks_first();
    while !block_id.is_none() {
        let cl_block = builder.create_block();
        state.set_block(block_id.index(), cl_block);
        block_id = cfg.block(block_id).list_next;
    }
}

// ---------------------------------------------------------------------------
// Guest register SSA promotion
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, PartialEq, Eq)]
enum RegScan {
    Unused,
    Single(OperandType),
    Conflict,
}

impl RegScan {
    fn observe(&mut self, ty: OperandType) {
        if ty == OperandType::None {
            *self = Self::Conflict;
            return;
        }
        match *self {
            Self::Unused => *self = Self::Single(ty),
            Self::Single(prev) if prev == ty => {}
            Self::Single(_) | Self::Conflict => *self = Self::Conflict,
        }
    }
}

/// The promoted guest registers one flush point transfers, one bit per
/// [`guest_reg_slot`].
#[derive(Clone, Copy)]
struct SyncPoint {
    /// The operation that is the flush point.
    op: OperationId,
    /// Registers to write back first: those possibly changed since the context
    /// last held their value.
    flush: u128,
    /// Registers to read back afterwards: those used before being overwritten.
    /// Empty unless the operation can change guest registers.
    reload: u128,
}

/// How one operation touches guest registers, one bit per [`guest_reg_slot`].
///
/// The parts take effect in field order.
struct RegOp {
    op: OperationId,
    /// Registers the operation reads.
    reads: u128,
    /// Bitmask of guest register slots whose dirty values must be written back
    /// to `NativeContext` at this point (`0` means no flush).
    flush_mask: u128,
    /// Registers whose old values nobody may rely on from this point on, so that
    /// they need no write-back even where `flush_mask` leaves them out.
    discards: u128,
    /// Whether the context may change, so that registers must be read back.
    reloads: bool,
    /// Registers the operation writes.
    writes: u128,
    /// The part of `writes` certain to replace the old value.
    overwrites: u128,
}

/// A lowered block and the range of its entries in the [`RegOp`] list.
struct BlockRegOps {
    block: BasicBlockId,
    ops: std::ops::Range<usize>,
}

/// Which guest register slots `op` writes back to the context (`flush_mask`),
/// which ones it invalidates without that (`discards`), and whether it reads
/// registers back afterwards (`reloads`).
///
/// The condition flags do not matter once the context has stopped (a return to
/// address 0), as no guest code runs in it any more. Every loop has such an exit, so
/// writing them back there would keep all four alive, and hence computed by every
/// `CMP`, for as long as the loop runs. All other exits write them back: guest code
/// may pass flags across calls and returns, even though AAPCS64 leaves them
/// undefined there.
fn register_sync(
    cfg: &crate::translation::ControlFlowGraph,
    op: &crate::intermediate_repr::OperationData,
) -> (u128, u128, bool) {
    match op.instruction {
        Instruction::Return if returns_to_zero(cfg, op) => {
            (ALL_GUEST_REG_SLOTS & !NZCV_REG_SLOTS, NZCV_REG_SLOTS, false)
        }
        Instruction::Return | Instruction::GuestReturn => (ALL_GUEST_REG_SLOTS, 0, false),
        Instruction::GuestCall => (ALL_GUEST_REG_SLOTS, 0, true),
        Instruction::Call | Instruction::Tailcall => match call_effect(cfg, op) {
            CallEffect::None => (0, 0, false),
            CallEffect::ReadsIntVecContext => (INT_VEC_REG_SLOTS, 0, false),
            CallEffect::ReadsWritesContext => (ALL_GUEST_REG_SLOTS, 0, true),
        },
        _ => (0, 0, false),
    }
}

/// Whether the [`Return`](Instruction::Return) `op` hands the dispatcher the address
/// 0, which only a stopped context does.
fn returns_to_zero(
    cfg: &crate::translation::ControlFlowGraph,
    op: &crate::intermediate_repr::OperationData,
) -> bool {
    op.sources
        .first()
        .is_some_and(|&target| is_const_zero(cfg, target))
}

/// Whether the operand `id` is the constant 0. Cranelift does not fold shifts by it
/// unless the amount has the type of the shifted value, and the operand of most
/// guest instructions is a register shifted by 0.
fn is_const_zero(cfg: &crate::translation::ControlFlowGraph, id: OperandId) -> bool {
    let operand = cfg.operand(id);
    operand.kind == OperandKind::Constant && operand.value == 0
}

/// Work out which registers each flush point has to transfer, appending them to
/// `sync_points` in order, and return the registers to load on function entry.
///
/// `blocks` lists every lowered block in block-list order, with its entries in
/// `ops`. A function that makes calls syncs its registers at each of them, and
/// Cranelift keeps even a load whose result is unused, so transferring only what
/// is needed is what makes keeping a function whole cheaper than splitting it.
fn plan_register_sync(
    cfg: &crate::translation::ControlFlowGraph,
    blocks: &[BlockRegOps],
    ops: &[RegOp],
    sync_points: &mut Vec<SyncPoint>,
) -> u128 {
    // Forward: the registers that may differ from the context on block entry.
    let mut dirty_in = vec![0u128; cfg.blocks().len()];
    let mut changed = true;
    while changed {
        changed = false;
        for entry in blocks {
            let mut dirty = dirty_in[entry.block.index() as usize];
            for op in &ops[entry.ops.clone()] {
                dirty &= !(op.flush_mask | op.discards);
                dirty |= op.writes;
            }
            let block = cfg.block(entry.block);
            for i in 0..block.successors_count() {
                let successor_dirty = &mut dirty_in[block.get_successor(i).index() as usize];
                if dirty & !*successor_dirty != 0 {
                    *successor_dirty |= dirty;
                    changed = true;
                }
            }
        }
    }
    for entry in blocks {
        let mut dirty = dirty_in[entry.block.index() as usize];
        for op in &ops[entry.ops.clone()] {
            if op.flush_mask != 0 {
                sync_points.push(SyncPoint {
                    op: op.op,
                    flush: dirty & op.flush_mask,
                    reload: 0,
                });
                dirty &= !(op.flush_mask | op.discards);
            }
            dirty |= op.writes;
        }
    }

    // Backward: the registers some path uses (or flushes) before overwriting.
    // Visiting blocks last-to-first converges in one pass for forward-only
    // control flow, plus one per loop nesting level. The last pass, which changes
    // nothing, leaves the final `reload` sets behind.
    let mut live_in = vec![0u128; cfg.blocks().len()];
    let mut changed = true;
    while changed {
        changed = false;
        let mut next_sync_point = sync_points.len();
        for entry in blocks.iter().rev() {
            let block = cfg.block(entry.block);
            let mut live = (0..block.successors_count()).fold(0u128, |live, i| {
                live | live_in[block.get_successor(i).index() as usize]
            });
            for op in ops[entry.ops.clone()].iter().rev() {
                live &= !op.overwrites;
                if op.flush_mask != 0 {
                    next_sync_point -= 1;
                    let point = &mut sync_points[next_sync_point];
                    if op.reloads {
                        point.reload = live;
                        live = 0;
                    }
                    live |= point.flush;
                }
                live |= op.reads;
            }
            let block_live_in = &mut live_in[entry.block.index() as usize];
            if *block_live_in != live {
                *block_live_in = live;
                changed = true;
            }
        }
    }
    live_in[cfg.entry().index() as usize]
}

/// A `NativeContext` field offset as a Cranelift load/store offset.
fn ctx_offset(offset: usize) -> i32 {
    i32::try_from(offset).expect("NativeContext offset fits in i32")
}

/// Emit an inline `FastJitTable` lookup of `target_pc` and return the host entry
/// point it finds, leaving the builder in the block that is reached with it.
///
/// Decrements `NativeContext.counter` by 1; when the budget reaches `<= 0`,
/// branches to a cold block calling `check_synchronization(ctx_ptr)` inline
/// (all guest registers are already flushed) — refilling the budget in place
/// with zero native host stack unwinds, and only jumping to `blk_exit(0)` if
/// the context stopped.
///
/// When `allow_resolve` is set (`lower_guest_call`), out-of-range or non-Tier-1
/// slots branch to a cold block calling `resolve_jit_target(target_pc)` inline:
/// a non-zero native entry jumps directly to `blk_found` without unwinding
/// caller frames, while `0` falls through cleanly to `blk_exit(target_pc)`.
///
/// `target_const` enables constant slot-offset folding against the function's
/// hoisted `fast_table_anchor` for direct `BL #imm` / `B #imm` calls.
/// `is_a64` skips the Thumb-state test, which only `AArch32` code can trip.
#[allow(clippy::too_many_lines)]
fn emit_fast_table_lookup(
    builder: &mut FunctionBuilder,
    state: &mut CodeGenState,
    ctx_ptr: Value,
    target_pc: Value,
    target_const: Option<u64>,
    is_a64: bool,
    allow_resolve: bool,
) -> Value {
    let blk_refill = builder.create_block();
    builder.set_cold_block(blk_refill);
    let blk_check_table = builder.create_block();
    let blk_load_entry = builder.create_block();
    let blk_found = builder.create_block();
    builder.append_block_param(blk_found, types::I64);
    let blk_exit = state.get_or_create_exit_block(builder);
    let exit_args = [BlockArg::Value(target_pc)];

    let blk_resolve = if allow_resolve {
        let block = builder.create_block();
        builder.set_cold_block(block);
        Some(block)
    } else {
        None
    };
    let (miss_block, miss_args): (cranelift_codegen::ir::Block, &[BlockArg]) =
        blk_resolve.map_or((blk_exit, &exit_args[..]), |resolve_blk| (resolve_blk, &[]));

    // 1. Decrement budget counter by 1; when < 0, refill inline in a cold block
    //    without unwinding the native call stack.
    let counter_off = ctx_offset(NativeContext::counter_offset());
    let cnt = builder
        .ins()
        .load(types::I32, MemFlags::trusted(), ctx_ptr, counter_off);
    let new_cnt = builder.ins().iadd_imm(cnt, -1);
    builder
        .ins()
        .store(MemFlags::trusted(), new_cnt, ctx_ptr, counter_off);
    let ok_cnt = builder
        .ins()
        .icmp_imm(IntCC::SignedGreaterThanOrEqual, new_cnt, 0);
    builder
        .ins()
        .brif(ok_cnt, blk_check_table, &[], blk_refill, &[]);

    // Cold budget refill: call `check_synchronization(ctx_ptr)` inline.
    builder.switch_to_block(blk_refill);
    let sync_sig = state.get_or_import_check_sync_sig(builder);
    let sync_fn = emit_host_fn_addr(
        builder,
        state,
        crate::instructions::native_interface::check_synchronization as *const () as usize as u64,
    );
    let sync_call = builder.ins().call_indirect(sync_sig, sync_fn, &[ctx_ptr]);
    let running = builder.inst_results(sync_call)[0];
    let zero_pc = builder.ins().iconst(types::I64, 0);
    builder.ins().brif(
        running,
        blk_check_table,
        &[],
        blk_exit,
        &[BlockArg::Value(zero_pc)],
    );

    // 2. Check target_pc alignment, non-Thumb mode (`TFlag == 0`), and bounds
    //    against `FastJitTable` (`ft_len == 0` disables) with one comparison:
    //    rotating the byte offset right by 2 yields the slot index when the
    //    target is aligned and otherwise carries the low bits into bits 63..62,
    //    past any table length. For constant aligned A64 targets (`BL #imm`),
    //    fold the slot offset against the hoisted `fast_table_anchor`.
    builder.switch_to_block(blk_check_table);
    let ft_base = state.fast_table_base.unwrap_or_else(|| {
        builder.ins().load(
            types::I64,
            MemFlags::trusted().with_readonly(),
            ctx_ptr,
            ctx_offset(NativeContext::fast_table_base_offset()),
        )
    });
    let ft_len = state.fast_table_len.unwrap_or_else(|| {
        builder.ins().load(
            types::I64,
            MemFlags::trusted().with_readonly(),
            ctx_ptr,
            ctx_offset(NativeContext::fast_table_len_offset()),
        )
    });
    let folded_slot = if is_a64 {
        match (target_const, state.fast_table_anchor) {
            (Some(target_u64), Some((anchor_pc, anchor_rel, anchor_slot_ptr)))
                if target_u64.trailing_zeros() >= 2 =>
            {
                let delta = i64::from_ne_bytes(target_u64.wrapping_sub(anchor_pc).to_ne_bytes());
                delta
                    .checked_mul(2)
                    .and_then(|d| i32::try_from(d).ok())
                    .map(|disp32| (delta, anchor_rel, anchor_slot_ptr, disp32))
            }
            _ => None,
        }
    } else {
        None
    };

    let rel = if let Some((delta, anchor_rel, _, _)) = folded_slot {
        if delta == 0 {
            anchor_rel
        } else {
            builder.ins().iadd_imm(anchor_rel, delta)
        }
    } else {
        let rel = builder.ins().isub(target_pc, ft_base);
        if is_a64 {
            rel
        } else {
            let tflag_off = ctx_offset(NativeContext::get_register_offset(
                crate::intermediate_repr::Register::new(
                    crate::state::PState::TFlag as i32,
                    crate::intermediate_repr::RegisterType::Flag,
                ),
            ));
            let tflag = builder
                .ins()
                .load(types::I32, MemFlags::trusted(), ctx_ptr, tflag_off);
            let tflag64 = builder.ins().uextend(types::I64, tflag);
            builder.ins().bor(rel, tflag64)
        }
    };
    let idx = builder.ins().rotr_imm(rel, 2);
    let in_range = builder.ins().icmp(IntCC::UnsignedLessThan, idx, ft_len);
    builder
        .ins()
        .brif(in_range, blk_load_entry, &[], miss_block, miss_args);

    // 3. Load flat table slot and verify Tier-1 bit (`raw & 1 != 0`).
    builder.switch_to_block(blk_load_entry);
    let raw = if let Some((_, _, anchor_slot_ptr, disp32)) = folded_slot {
        builder
            .ins()
            .load(types::I64, MemFlags::trusted(), anchor_slot_ptr, disp32)
    } else {
        let ft_ptr = state.fast_table_ptr.unwrap_or_else(|| {
            builder.ins().load(
                types::I64,
                MemFlags::trusted().with_readonly(),
                ctx_ptr,
                ctx_offset(NativeContext::fast_table_ptr_offset()),
            )
        });
        let byte_off = builder.ins().ishl_imm(idx, 3);
        let slot_addr = builder.ins().iadd(ft_ptr, byte_off);
        builder
            .ins()
            .load(types::I64, MemFlags::trusted(), slot_addr, 0)
    };
    let is_tier1 = builder.ins().band_imm(raw, 1);
    let untagged = builder.ins().band_imm(raw, -2i64);
    builder.ins().brif(
        is_tier1,
        blk_found,
        &[BlockArg::Value(untagged)],
        miss_block,
        miss_args,
    );

    // Cold inline target resolver for `lower_guest_call` (Tier-0 / uncompiled /
    // out-of-table targets): resolves natively without unwinding caller frames.
    if let Some(resolve_blk) = blk_resolve {
        builder.switch_to_block(resolve_blk);
        let resolve_sig = state.get_or_import_resolve_target_sig(builder);
        let resolve_fn = emit_host_fn_addr(
            builder,
            state,
            crate::instructions::native_interface::resolve_jit_target as *const () as usize as u64,
        );
        let resolve_call = builder
            .ins()
            .call_indirect(resolve_sig, resolve_fn, &[target_pc]);
        let resolved_ptr = builder.inst_results(resolve_call)[0];
        builder.ins().brif(
            resolved_ptr,
            blk_found,
            &[BlockArg::Value(resolved_ptr)],
            blk_exit,
            &exit_args,
        );
    }

    builder.switch_to_block(blk_found);
    builder.block_params(blk_found)[0]
}

/// Emit a `FastJitTable` lookup ([`emit_fast_table_lookup`]) + zero-stack-growth
/// `return_call_indirect` (`jmp rax`) for Tier-1 (`OPTIMIZE | GUEST_ABI`) exits on
/// `x86_64`.
fn emit_fast_table_tail_chain(
    builder: &mut FunctionBuilder,
    state: &mut CodeGenState,
    ctx_ptr: Value,
    target_pc: Value,
    target_const: Option<u64>,
    is_a64: bool,
) {
    let fn_ptr = emit_fast_table_lookup(
        builder,
        state,
        ctx_ptr,
        target_pc,
        target_const,
        is_a64,
        false,
    );
    let sig_ref = state.get_or_import_tail_sig(builder);
    builder
        .ins()
        .return_call_indirect(sig_ref, fn_ptr, &[ctx_ptr]);
}

/// Lower a [`GuestCall`](Instruction::GuestCall): sources `[target, return_address]`.
///
/// A host `call` paired with the host `ret` of [`lower_guest_return`] lets the CPU
/// predict guest returns, which it cannot do when they are indirect jumps.
///
/// The callee hands back the guest address to run next. Only if that is the
/// return address does this function go on; otherwise it passes the address to its
/// own caller. A `longjmp`, a fiber switch, a stopped context, or a callee that
/// had to leave for the dispatcher all unwind the host stack this way, one frame
/// at a time.
///
/// Comparing addresses is enough even when the same call is pending in several
/// frames (recursion, or fibers that share code). The whole guest state is in the
/// context at this point and everything live is read back from it, so continuing
/// here does exactly what dispatching to the return address would do, whichever
/// frame it happens in.
fn lower_guest_call(
    cfg: &crate::translation::ControlFlowGraph,
    builder: &mut FunctionBuilder,
    state: &mut CodeGenState,
    op: &crate::intermediate_repr::OperationData,
    op_id: OperationId,
) -> Result<(), CodeGenError> {
    let target_src = op.get_source(0);
    let target_pc = resolve_operand(cfg, builder, state, target_src);
    let target_const = {
        let opnd = cfg.operand(target_src);
        (opnd.kind == OperandKind::Constant).then_some(opnd.value)
    };
    let return_pc = cfg.operand(op.get_source(1)).value;
    let Some(ctx_ptr) = state.ctx_ptr else {
        return Err(CodeGenError::InvalidOperand(
            "guest call without a guest context".to_owned(),
        ));
    };
    let sync = state.take_sync_point(op_id);
    flush_guest_registers(builder, state, sync.flush);
    emit_check_fp_mode_exit(builder, state);

    // Unwind to the dispatcher rather than nest without bound.
    let blk_exit = state.get_or_create_exit_block(builder);
    let blk_lookup = builder.create_block();
    let depth_off = ctx_offset(NativeContext::call_depth_offset());
    let depth = builder
        .ins()
        .load(types::I32, MemFlags::trusted(), ctx_ptr, depth_off);
    let has_room = builder.ins().icmp_imm(
        IntCC::SignedLessThan,
        depth,
        i64::from(NativeContext::MAX_CALL_DEPTH),
    );
    builder.ins().brif(
        has_room,
        blk_lookup,
        &[],
        blk_exit,
        &[BlockArg::Value(target_pc)],
    );
    builder.switch_to_block(blk_lookup);
    let fn_ptr =
        emit_fast_table_lookup(builder, state, ctx_ptr, target_pc, target_const, true, true);

    let nested = builder.ins().iadd_imm(depth, 1);
    builder
        .ins()
        .store(MemFlags::trusted(), nested, ctx_ptr, depth_off);
    let sig_ref = state.get_or_import_tail_sig(builder);
    let call = builder.ins().call_indirect(sig_ref, fn_ptr, &[ctx_ptr]);
    let next_pc = builder.inst_results(call)[0];
    // Every host function leaves the depth as it found it, so step back from the
    // stored value instead of keeping `depth` alive across the call.
    let nested = builder
        .ins()
        .load(types::I32, MemFlags::trusted(), ctx_ptr, depth_off);
    let depth = builder.ins().iadd_imm(nested, -1);
    builder
        .ins()
        .store(MemFlags::trusted(), depth, ctx_ptr, depth_off);

    let blk_returned = builder.create_block();
    let returned = builder
        .ins()
        .icmp_imm(IntCC::Equal, next_pc, return_pc as i64);
    builder.ins().brif(
        returned,
        blk_returned,
        &[],
        blk_exit,
        &[BlockArg::Value(next_pc)],
    );
    builder.switch_to_block(blk_returned);
    emit_check_fp_mode_enter(builder, state);
    reload_guest_registers(builder, state, sync.reload);
    Ok(())
}

/// Lower a [`GuestReturn`](Instruction::GuestReturn): sources `[target]`.
///
/// Under a native call this is a host `ret`, whatever the target: the calling
/// frame checks it (see [`lower_guest_call`]). With no such call there is nobody
/// but the dispatcher to return to, so optimized code chains to the target.
fn lower_guest_return(
    cctx: &CompilerContext,
    builder: &mut FunctionBuilder,
    state: &mut CodeGenState,
    op: &crate::intermediate_repr::OperationData,
    op_id: OperationId,
) {
    let target_pc = resolve_operand(&cctx.cfg, builder, state, op.get_source(0));
    let sync = state.take_sync_point(op_id);
    flush_guest_registers(builder, state, sync.flush);
    emit_check_fp_mode_exit(builder, state);

    let is_chained = cfg!(target_arch = "x86_64")
        && cctx
            .options
            .contains(CompilerOptions::GUEST_ABI.union(CompilerOptions::OPTIMIZE));
    if let Some(ctx_ptr) = state.ctx_ptr.filter(|_| is_chained) {
        let blk_ret = builder.create_block();
        let blk_chain = state.get_or_create_return_chain_block(builder);
        let depth = builder.ins().load(
            types::I32,
            MemFlags::trusted(),
            ctx_ptr,
            ctx_offset(NativeContext::call_depth_offset()),
        );
        builder.ins().brif(
            depth,
            blk_ret,
            &[],
            blk_chain,
            &[BlockArg::Value(target_pc)],
        );
        builder.switch_to_block(blk_ret);
    }
    builder.ins().return_(&[target_pc]);
}

/// Fill in the blocks shared by all exits of the function, if any exit uses them.
fn emit_shared_blocks(builder: &mut FunctionBuilder, state: &mut CodeGenState) {
    let Some(ctx_ptr) = state.ctx_ptr else {
        return;
    };
    // The chain comes first because its lookup can miss, which needs the exit.
    if let Some(block) = state.return_chain_block {
        builder.switch_to_block(block);
        let target_pc = builder.block_params(block)[0];
        // Only A64 code has `GuestReturn`s.
        emit_fast_table_tail_chain(builder, state, ctx_ptr, target_pc, None, true);
    }
    if let Some(block) = state.exit_block {
        builder.switch_to_block(block);
        let next_pc = builder.block_params(block)[0];
        // The dispatcher refills an exhausted budget, but a calling frame may get
        // to continue at `next_pc` first. Its synchronization points recognize
        // only a budget of exactly zero, so never leave a negative one.
        let counter_off = ctx_offset(NativeContext::counter_offset());
        let cnt = builder
            .ins()
            .load(types::I32, MemFlags::trusted(), ctx_ptr, counter_off);
        let zero = builder.ins().iconst(types::I32, 0);
        let has_budget = builder.ins().icmp(IntCC::SignedGreaterThan, cnt, zero);
        let cnt = builder.ins().select(has_budget, cnt, zero);
        builder
            .ins()
            .store(MemFlags::trusted(), cnt, ctx_ptr, counter_off);
        builder.ins().return_(&[next_pc]);
    }
}

/// Store the promoted guest registers among `slots` back to `NativeContext`.
fn flush_guest_registers(builder: &mut FunctionBuilder, state: &CodeGenState, slots: u128) {
    let Some(base) = state.ctx_ptr else {
        return;
    };
    for p in state.promoted_in(slots) {
        let val = builder.use_var(p.var);
        builder
            .ins()
            .store(MemFlags::trusted(), val, base, p.offset);
    }
}

/// Read the promoted guest registers among `slots` back from `NativeContext` after
/// a call that may have changed them (e.g. `svc` or `SoftFloat` FPSR).
fn reload_guest_registers(builder: &mut FunctionBuilder, state: &CodeGenState, slots: u128) {
    let Some(base) = state.ctx_ptr else {
        return;
    };
    for p in state.promoted_in(slots) {
        let val = builder
            .ins()
            .load(p.cl_ty, MemFlags::trusted(), base, p.offset);
        builder.def_var(p.var, val);
    }
}

// ---------------------------------------------------------------------------
// Guest FP mode
// ---------------------------------------------------------------------------

/// Enter the guest FP mode, if the function [needs it](CodeGenState::needs_fp_sync)
/// and the guest FPCR selects one other than the host default.
///
/// Cranelift models FP arithmetic as pure, so nothing but data dependencies keeps
/// it behind the mode change. Hence this must come right before the promoted guest
/// registers are loaded from the context: every FP operation on guest values then
/// depends on one of those loads, which cannot move above the call.
fn emit_check_fp_mode_enter(builder: &mut FunctionBuilder, state: &mut CodeGenState) {
    #[cfg(target_arch = "x86_64")]
    emit_fp_mode_switch(
        builder,
        state,
        crate::instructions::arm_fp_mode::host_enter_arm_fp_mode as *const () as usize as u64,
        true,
    );
    #[cfg(not(target_arch = "x86_64"))]
    let _ = (builder, state);
}

/// Restore the host default FP mode, if the function
/// [needs the guest one](CodeGenState::needs_fp_sync) and the guest FPCR selects
/// another.
///
/// This must come right after the registers are flushed, both to see an FPCR that
/// this function changed and because the stores are what keeps the FP arithmetic
/// behind the flushed values in front of the mode change (see
/// [`emit_check_fp_mode_enter`]). No guest register is live any more by then.
fn emit_check_fp_mode_exit(builder: &mut FunctionBuilder, state: &mut CodeGenState) {
    #[cfg(target_arch = "x86_64")]
    emit_fp_mode_switch(
        builder,
        state,
        crate::instructions::arm_fp_mode::host_reset_arm_fp_mode as *const () as usize as u64,
        false,
    );
    #[cfg(not(target_arch = "x86_64"))]
    let _ = (builder, state);
}

/// Call the FP-mode switch helper `fn_addr` from a cold block unless the FPCR in the
/// native context selects the host default mode (round-to-nearest, no flush-to-zero),
/// and leave the builder in the block that is reached either way.
///
/// The FPCR is read from the context rather than from promoted registers, so
/// checking it neither ties up host registers nor adds to what is reloaded.
#[cfg(target_arch = "x86_64")]
fn emit_fp_mode_switch(
    builder: &mut FunctionBuilder,
    state: &mut CodeGenState,
    fn_addr: u64,
    takes_ctx: bool,
) {
    use crate::state::FpState;

    let Some(ctx_ptr) = state.ctx_ptr.filter(|_| state.needs_fp_sync) else {
        return;
    };
    let flag_offset = |flag: FpState| {
        ctx_offset(NativeContext::get_register_offset(Register::new(
            flag as i32,
            RegisterType::FpFlag,
        )))
    };
    // The two rounding-mode flags are adjacent `u32`s at an 8-byte boundary, so one
    // load covers both.
    let rmode_offset = flag_offset(FpState::RMode0Flag);
    debug_assert_eq!(flag_offset(FpState::RMode1Flag), rmode_offset + 4);
    debug_assert_eq!(rmode_offset % 8, 0);
    let rmode = builder
        .ins()
        .load(types::I64, MemFlags::trusted(), ctx_ptr, rmode_offset);
    let fz = builder.ins().load(
        types::I32,
        MemFlags::trusted(),
        ctx_ptr,
        flag_offset(FpState::FzFlag),
    );
    let fz = builder.ins().uextend(types::I64, fz);
    let non_default = builder.ins().bor(rmode, fz);

    let blk_switch = builder.create_block();
    builder.set_cold_block(blk_switch);
    let blk_done = builder.create_block();
    builder
        .ins()
        .brif(non_default, blk_switch, &[], blk_done, &[]);

    builder.switch_to_block(blk_switch);
    let sig = state.get_or_import_fp_mode_sig(builder, takes_ctx);
    let helper = emit_host_fn_addr(builder, state, fn_addr);
    let args: &[Value] = if takes_ctx { &[ctx_ptr] } else { &[] };
    builder.ins().call_indirect(sig, helper, args);
    builder.ins().jump(blk_done, &[]);

    builder.switch_to_block(blk_done);
}

// ---------------------------------------------------------------------------
// CFG lowering
// ---------------------------------------------------------------------------

/// Walk the CFG in block-list order and lower each operation.
fn lower_cfg(
    cctx: &CompilerContext,
    builder: &mut FunctionBuilder,
    state: &mut CodeGenState,
) -> Result<(), CodeGenError> {
    let cfg = &cctx.cfg;

    // Emit the dedicated entry/param block: single-pass CFG analysis (arguments,
    // hoisted `memory_base`, single-block `LocalVariable` classification, and
    // guest register promotion), then jump to the CFG entry block.
    let param_block = state.param_block.expect("param block created");
    builder.switch_to_block(param_block);
    state.ctx_ptr = builder.block_params(param_block).first().copied();
    // The CFG entry block may be a loop header, so the mode is entered out here. The
    // check then runs once, and a loop-invariant FP operation can be hoisted no
    // further than the block this leaves the builder in, which is behind it.
    emit_check_fp_mode_enter(builder, state);
    analyze_and_setup_entry(cctx, builder, state, param_block);
    let cfg_entry = state
        .get_block(cfg.entry().index())
        .expect("cfg entry block");
    builder.ins().jump(cfg_entry, &[]);

    let mut block_id = cfg.blocks_first();

    while !block_id.is_none() {
        let cl_block = state.get_block(block_id.index()).expect("cfg block");
        builder.switch_to_block(cl_block);

        // Walk the operation linked list for this block.
        let block = cfg.block(block_id);
        let mut op_id = block.operations_first;

        while !op_id.is_none() {
            lower_operation(cctx, builder, state, op_id, block_id)?;
            op_id = cfg.operation(op_id).list_next;
        }

        // Ensure the block is terminated. If the last operation was not a
        // branch/return, emit a fall-through jump to the next block.
        ensure_block_terminated(cfg, builder, state, block_id);

        block_id = cfg.block(block_id).list_next;
    }
    emit_shared_blocks(builder, state);

    // Seal every block only after all blocks and their edges are emitted: a
    // loop header's predecessors include the later back-edge, so per-block
    // sealing in list order would seal it before that edge is known.
    builder.seal_all_blocks();
    Ok(())
}

/// Single-pass entry setup: classifies `LocalVariable`s for direct SSA value
/// bypass, binds `LoadArgument` operands, hoists `NativeContext.memory_base`
/// once as an immutable readonly load, and promotes guest registers into SSA
/// `Variable`s (loading only those live on entry, and planning which ones each
/// flush point transfers).
#[allow(clippy::too_many_lines)]
fn analyze_and_setup_entry(
    cctx: &CompilerContext,
    builder: &mut FunctionBuilder,
    state: &mut CodeGenState,
    entry_block: cranelift_codegen::ir::Block,
) {
    let cfg = &cctx.cfg;
    let params = builder.block_params(entry_block).to_vec();
    let do_promote = state.ctx_ptr.is_some()
        && (cctx.options.contains(CompilerOptions::OPTIMIZE)
            || cfg.blocks_count() <= TIER0_PROMOTE_MAX_BLOCKS);

    let mut scan = [RegScan::Unused; TOTAL_GUEST_REG_SLOTS];
    let mut reg_ops: Vec<RegOp> = Vec::new();
    let mut block_reg_ops: Vec<BlockRegOps> = Vec::new();
    let mut uses_memory_base = false;
    let is_chained = cfg!(target_arch = "x86_64")
        && cctx
            .options
            .contains(CompilerOptions::GUEST_ABI.union(CompilerOptions::OPTIMIZE));
    let is_a64 = cctx.options.contains(CompilerOptions::A64_GUEST);
    let mut uses_fast_table = false;
    let mut first_const_fast_target: Option<u64> = None;
    let mut load_args: Vec<(OperandId, usize)> = Vec::new();

    let ensure_local_slot = |defs: &mut Vec<u32>, idx: usize| {
        if idx >= defs.len() {
            defs.resize(idx + 1, DEF_BLOCK_NONE);
        }
    };

    // Single linear pass over all CFG operations.
    let mut block_id = cfg.blocks_first();
    while !block_id.is_none() {
        let bidx = block_id.index();
        let first_reg_op = reg_ops.len();
        let mut op_id = cfg.block(block_id).operations_first;
        while !op_id.is_none() {
            let op = cfg.operation(op_id);
            let inst = op.instruction;
            let (flush_mask, discards, reloads) = register_sync(cfg, op);
            let mut reg_op = RegOp {
                op: op_id,
                reads: 0,
                flush_mask,
                discards,
                reloads,
                writes: 0,
                overwrites: 0,
            };
            if inst == Instruction::LoadMemoryBase {
                uses_memory_base = true;
            } else if inst == Instruction::GuestCall {
                uses_fast_table = true;
                if first_const_fast_target.is_none() {
                    let target_op = cfg.operand(op.get_source(0));
                    if target_op.kind == OperandKind::Constant
                        && target_op.value.trailing_zeros() >= 2
                    {
                        first_const_fast_target = Some(target_op.value);
                    }
                }
            } else if is_chained {
                if inst == Instruction::GuestReturn {
                    uses_fast_table = true;
                } else if inst == Instruction::Return && !op.sources.is_empty() {
                    let target_op = cfg.operand(op.get_source(0));
                    if !(target_op.kind == OperandKind::Constant && target_op.value == 0) {
                        uses_fast_table = true;
                        if is_a64
                            && first_const_fast_target.is_none()
                            && target_op.kind == OperandKind::Constant
                            && target_op.value.trailing_zeros() >= 2
                        {
                            first_const_fast_target = Some(target_op.value);
                        }
                    }
                }
            }
            for &src_id in &op.sources {
                if src_id.is_none() {
                    continue;
                }
                let operand = cfg.operand(src_id);
                match operand.kind {
                    OperandKind::Register if do_promote => {
                        let reg = Register::unpack(operand.value);
                        if let Some(slot) = guest_reg_slot(reg) {
                            scan[slot].observe(operand.ty);
                            reg_op.reads |= 1u128 << slot;
                        }
                    }
                    OperandKind::LocalVariable => {
                        let idx = src_id.index() as usize;
                        ensure_local_slot(&mut state.local_def_block, idx);
                        let cur = state.local_def_block[idx];
                        if cur != bidx && cur != DEF_BLOCK_PARAM {
                            state.local_def_block[idx] = DEF_BLOCK_NEEDS_VAR;
                        }
                    }
                    _ => {}
                }
            }
            for &dest_id in &op.destinations {
                if dest_id.is_none() {
                    continue;
                }
                let operand = cfg.operand(dest_id);
                match operand.kind {
                    OperandKind::Register if do_promote => {
                        let reg = Register::unpack(operand.value);
                        if let Some(slot) = guest_reg_slot(reg) {
                            scan[slot].observe(operand.ty);
                            reg_op.writes |= 1u128 << slot;
                            // Every register write is a `Copy`; anything else is
                            // conservatively not treated as a definition.
                            if inst == Instruction::Copy {
                                reg_op.overwrites |= 1u128 << slot;
                            }
                        }
                    }
                    OperandKind::LocalVariable => {
                        let idx = dest_id.index() as usize;
                        ensure_local_slot(&mut state.local_def_block, idx);
                        if inst == Instruction::LoadArgument {
                            let arg_idx_operand = cfg.operand(op.get_source(0));
                            if arg_idx_operand.kind == OperandKind::Constant {
                                #[allow(clippy::cast_possible_truncation)]
                                let arg_i = arg_idx_operand.value as usize;
                                if arg_i < params.len() {
                                    load_args.push((dest_id, arg_i));
                                    if state.local_def_block[idx] == DEF_BLOCK_NONE {
                                        state.local_def_block[idx] = DEF_BLOCK_PARAM;
                                    } else {
                                        state.local_def_block[idx] = DEF_BLOCK_NEEDS_VAR;
                                    }
                                    continue;
                                }
                            }
                        }
                        if state.local_def_block[idx] == DEF_BLOCK_NONE {
                            state.local_def_block[idx] = bidx;
                        } else {
                            state.local_def_block[idx] = DEF_BLOCK_NEEDS_VAR;
                        }
                    }
                    _ => {}
                }
            }
            if reg_op.flush_mask != 0 || (reg_op.reads | reg_op.writes) != 0 {
                reg_ops.push(reg_op);
            }
            op_id = op.list_next;
        }
        block_reg_ops.push(BlockRegOps {
            block: block_id,
            ops: first_reg_op..reg_ops.len(),
        });
        block_id = cfg.block(block_id).list_next;
    }
    let live_on_entry = plan_register_sync(cfg, &block_reg_ops, &reg_ops, &mut state.sync_points);

    // Bind `LoadArgument` operands directly in `param_block` (dominates all blocks).
    for (dest_id, arg_i) in load_args {
        let val = params[arg_i];
        if state.is_direct_local(dest_id.index()) {
            state.set_cached_value(dest_id.index(), val);
        } else {
            let cl_ty = to_cl_type(cfg.operand(dest_id).ty);
            let var = state.get_or_create_var(dest_id, cl_ty, builder);
            builder.def_var(var, val);
        }
    }

    // Hoist immutable `NativeContext.memory_base` once in `param_block`.
    if uses_memory_base {
        if let Some(base) = state.ctx_ptr {
            let offset = i32::try_from(NativeContext::memory_base_offset())
                .expect("memory_base offset fits in i32");
            let mem_base = builder.ins().load(
                types::I64,
                MemFlags::trusted().with_readonly(),
                base,
                offset,
            );
            state.memory_base = Some(mem_base);
        }
    }

    // Hoist immutable `FastJitTable` descriptor fields once in `param_block`
    // (identical to `memory_base`), plus a precomputed slot-pointer anchor for
    // constant direct `BL #imm` / `B #imm` calls.
    if uses_fast_table {
        if let Some(base) = state.ctx_ptr {
            let ro = MemFlags::trusted().with_readonly();
            let ft_ptr = builder.ins().load(
                types::I64,
                ro,
                base,
                ctx_offset(NativeContext::fast_table_ptr_offset()),
            );
            let ft_base = builder.ins().load(
                types::I64,
                ro,
                base,
                ctx_offset(NativeContext::fast_table_base_offset()),
            );
            let ft_len = builder.ins().load(
                types::I64,
                ro,
                base,
                ctx_offset(NativeContext::fast_table_len_offset()),
            );
            state.fast_table_ptr = Some(ft_ptr);
            state.fast_table_base = Some(ft_base);
            state.fast_table_len = Some(ft_len);
            if let Some(anchor_pc) = first_const_fast_target {
                let anchor_val = builder
                    .ins()
                    .iconst(types::I64, i64::from_ne_bytes(anchor_pc.to_ne_bytes()));
                let anchor_rel = builder.ins().isub(anchor_val, ft_base);
                let anchor_byte_off = builder.ins().ishl_imm(anchor_rel, 1);
                let anchor_slot_ptr = builder.ins().iadd(ft_ptr, anchor_byte_off);
                state.fast_table_anchor = Some((anchor_pc, anchor_rel, anchor_slot_ptr));
            }
        }
    }

    // Promote single-type guest architectural registers into SSA `Variable`s.
    // A register every path defines before reading (or writing back) needs no
    // initial load.
    if do_promote {
        if let Some(base) = state.ctx_ptr {
            for (slot, reg_scan) in scan.iter().enumerate() {
                if let RegScan::Single(ir_ty) = *reg_scan {
                    let reg = register_from_slot(slot);
                    let offset = i32::try_from(NativeContext::get_register_offset(reg))
                        .expect("register offset fits in i32");
                    let cl_ty = to_cl_type(ir_ty);
                    let var = builder.declare_var(cl_ty);
                    if live_on_entry & (1u128 << slot) != 0 {
                        let initial = builder.ins().load(cl_ty, MemFlags::trusted(), base, offset);
                        builder.def_var(var, initial);
                    }
                    state.promoted_regs[slot] = Some(PromotedReg { var, cl_ty, offset });
                    #[allow(clippy::cast_possible_truncation)]
                    let slot_u8 = slot as u8;
                    state.promoted_indices.push(slot_u8);
                }
            }
        }
    }
}

/// Ensure a block ends with a terminator instruction.
fn ensure_block_terminated(
    cfg: &crate::translation::ControlFlowGraph,
    builder: &mut FunctionBuilder,
    state: &CodeGenState,
    block_id: BasicBlockId,
) {
    // Check if the block's last operation was already a terminator.
    let block = cfg.block(block_id);
    if !block.operations_last.is_none() {
        let last_op = cfg.operation(block.operations_last);
        match last_op.instruction {
            Instruction::Return | Instruction::Tailcall | Instruction::GuestReturn => return,
            Instruction::BranchIf => return,
            _ => {}
        }
    }

    let block = cfg.block(block_id);
    let succ_count = block.successors_count();

    if succ_count == 0 {
        // No successors and no terminator: emit a trap (unreachable code).
        builder
            .ins()
            .trap(cranelift_codegen::ir::TrapCode::unwrap_user(1));
    } else if succ_count == 1 {
        // Unconditional jump to the single successor.
        let target = block.get_successor(0);
        if let Some(cl_target) = state.get_block(target.index()) {
            builder.ins().jump(cl_target, &[]);
        } else {
            builder
                .ins()
                .trap(cranelift_codegen::ir::TrapCode::unwrap_user(1));
        }
    }
    // If succ_count == 2, the BranchIf lowering should have already
    // emitted the conditional branch + fallthrough jump.
}

// ---------------------------------------------------------------------------
// Operation lowering
// ---------------------------------------------------------------------------

/// Resolve an operand to a Cranelift Value.
fn resolve_operand(
    cfg: &crate::translation::ControlFlowGraph,
    builder: &mut FunctionBuilder,
    state: &mut CodeGenState,
    operand_id: OperandId,
) -> Value {
    if operand_id.is_none() {
        // Return a dummy zero value for NONE operands.
        return builder.ins().iconst(types::I64, 0);
    }

    // Check cache first.
    if let Some(val) = state.get_cached_value(operand_id.index()) {
        return val;
    }

    let operand = cfg.operand(operand_id);
    let cl_ty = to_cl_type(operand.ty);

    match operand.kind {
        OperandKind::Constant => {
            // Do NOT cache constants in `state.value_cache`: a constant first
            // used in a cold or non-dominating block would otherwise be reused
            // in later blocks where it is not dominated, triggering Cranelift's
            // `EntryLivein` register-allocator error. Cranelift's own GVN/egraph
            // deduplicates `iconst` safely with full dominance tracking.
            materialize_constant(builder, operand.ty, operand.value)
        }
        OperandKind::LocalVariable => {
            let var = state.get_or_create_var(operand_id, cl_ty, builder);
            builder.use_var(var)
        }
        OperandKind::Register => {
            // Promoted guest registers stay in Cranelift SSA variables (host CPU
            // registers) across the function; unpromoted fall back to context load.
            if let Some(base) = state.ctx_ptr {
                let reg = Register::unpack(operand.value);
                if let Some(slot) = guest_reg_slot(reg) {
                    if let Some(p) = state.promoted_regs[slot] {
                        return builder.use_var(p.var);
                    }
                }
                let offset = i32::try_from(NativeContext::get_register_offset(reg))
                    .expect("register offset fits in i32");
                builder.ins().load(cl_ty, MemFlags::trusted(), base, offset)
            } else {
                // No context bound (non-guest function): fall back to a proxy
                // variable, matching the previous behaviour.
                let var = state.get_or_create_var(operand_id, cl_ty, builder);
                builder.use_var(var)
            }
        }
        _ => {
            // Label, Memory, Undefined, None -- produce a zero.
            builder.ins().iconst(types::I64, 0)
        }
    }
}

/// Materialize a constant operand as a Cranelift Value.
fn materialize_constant(builder: &mut FunctionBuilder, ty: OperandType, value: u64) -> Value {
    match ty {
        OperandType::I32 => {
            #[allow(clippy::cast_possible_wrap)]
            let v = value as i32;
            builder.ins().iconst(types::I32, i64::from(v))
        }
        OperandType::I64 => {
            #[allow(clippy::cast_possible_wrap)]
            let v = value as i64;
            builder.ins().iconst(types::I64, v)
        }
        OperandType::FP32 => {
            let f = f32::from_bits(value as u32);
            builder.ins().f32const(f)
        }
        OperandType::FP64 => {
            let f = f64::from_bits(value);
            builder.ins().f64const(f)
        }
        OperandType::V128 => {
            // Represent as i64 for now; full vector constant support deferred.
            #[allow(clippy::cast_possible_wrap)]
            let v = value as i64;
            builder.ins().iconst(types::I64, v)
        }
        OperandType::None => builder.ins().iconst(types::I64, 0),
    }
}

/// Read a lane index from a constant operand (the index the IR emitter encoded
/// for a vector extract/insert).
fn lane_index(cfg: &crate::translation::ControlFlowGraph, idx_id: OperandId) -> u8 {
    (cfg.operand(idx_id).value & 0xFF) as u8
}

/// Define a destination operand variable with the given Cranelift Value.
fn define_dest(
    cfg: &crate::translation::ControlFlowGraph,
    builder: &mut FunctionBuilder,
    state: &mut CodeGenState,
    dest_id: OperandId,
    val: Value,
) {
    if dest_id.is_none() {
        return;
    }
    let operand = cfg.operand(dest_id);

    // Writes to a guest register update the promoted SSA variable (flushed on
    // Call/Return) or store directly into the NativeContext when unpromoted.
    if operand.kind == OperandKind::Register {
        if let Some(base) = state.ctx_ptr {
            let reg = Register::unpack(operand.value);
            if let Some(slot) = guest_reg_slot(reg) {
                if let Some(p) = state.promoted_regs[slot] {
                    builder.def_var(p.var, val);
                    return;
                }
            }
            let offset = i32::try_from(NativeContext::get_register_offset(reg))
                .expect("register offset fits in i32");
            builder.ins().store(MemFlags::trusted(), val, base, offset);
            return;
        }
    }

    let cl_ty = to_cl_type(operand.ty);
    // Env-gated (`LOWER_TRACE`, cached in OnceLock) mismatch diagnostic.
    if lower_trace_enabled() {
        let actual = builder.func.dfg.value_type(val);
        if actual != cl_ty {
            let inst = CURRENT_INST.with(std::cell::Cell::get);
            eprintln!(
                "[lower] def_var mismatch: inst {inst:?} declared {cl_ty} (ir {:?}) value {actual}",
                operand.ty
            );
        }
    }
    if operand.kind == OperandKind::LocalVariable && state.is_direct_local(dest_id.index()) {
        state.set_cached_value(dest_id.index(), val);
        return;
    }
    let var = state.get_or_create_var(dest_id, cl_ty, builder);
    builder.def_var(var, val);
}

thread_local! {
    /// The IR instruction currently being lowered, for the `LOWER_TRACE`
    /// mismatch diagnostic in [`define_dest`].
    static CURRENT_INST: std::cell::Cell<Option<Instruction>> = const { std::cell::Cell::new(None) };
}

/// Lower a single operation to Cranelift IR.
#[allow(clippy::too_many_lines)]
fn lower_operation(
    cctx: &CompilerContext,
    builder: &mut FunctionBuilder,
    state: &mut CodeGenState,
    op_id: OperationId,
    block_id: BasicBlockId,
) -> Result<(), CodeGenError> {
    let cfg = &cctx.cfg;
    let op = cfg.operation(op_id);
    let inst = op.instruction;
    let dest_id = op.destination();
    CURRENT_INST.with(|c| c.set(Some(inst)));

    match inst {
        // -- Arithmetic -----------------------------------------------------
        Instruction::Add => {
            let (s0, s1) = (op.get_source(0), op.get_source(1));
            let a = resolve_operand(cfg, builder, state, s0);
            let b = resolve_operand(cfg, builder, state, s1);
            let ty = cfg.operand(s0).ty;
            let result = if ty == OperandType::FP32 || ty == OperandType::FP64 {
                builder.ins().fadd(a, b)
            } else {
                builder.ins().iadd(a, b)
            };
            define_dest(cfg, builder, state, dest_id, result);
        }
        Instruction::Subtract => {
            let (s0, s1) = (op.get_source(0), op.get_source(1));
            let a = resolve_operand(cfg, builder, state, s0);
            let b = resolve_operand(cfg, builder, state, s1);
            let ty = cfg.operand(s0).ty;
            let result = if ty == OperandType::FP32 || ty == OperandType::FP64 {
                builder.ins().fsub(a, b)
            } else {
                builder.ins().isub(a, b)
            };
            define_dest(cfg, builder, state, dest_id, result);
        }
        Instruction::Multiply => {
            let (s0, s1) = (op.get_source(0), op.get_source(1));
            let a = resolve_operand(cfg, builder, state, s0);
            let b = resolve_operand(cfg, builder, state, s1);
            let ty = cfg.operand(s0).ty;
            let result = if ty == OperandType::FP32 || ty == OperandType::FP64 {
                builder.ins().fmul(a, b)
            } else {
                builder.ins().imul(a, b)
            };
            define_dest(cfg, builder, state, dest_id, result);
        }
        Instruction::Divide => {
            let (s0, s1) = (op.get_source(0), op.get_source(1));
            let a = resolve_operand(cfg, builder, state, s0);
            let b = resolve_operand(cfg, builder, state, s1);
            let ty = cfg.operand(s0).ty;
            let result = if ty == OperandType::FP32 || ty == OperandType::FP64 {
                builder.ins().fdiv(a, b)
            } else {
                builder.ins().sdiv(a, b)
            };
            define_dest(cfg, builder, state, dest_id, result);
        }
        Instruction::DivideUI => {
            let (s0, s1) = (op.get_source(0), op.get_source(1));
            let a = resolve_operand(cfg, builder, state, s0);
            let b = resolve_operand(cfg, builder, state, s1);
            let result = builder.ins().udiv(a, b);
            define_dest(cfg, builder, state, dest_id, result);
        }
        Instruction::Negate => {
            let s0 = op.get_source(0);
            let a = resolve_operand(cfg, builder, state, s0);
            let ty = cfg.operand(s0).ty;
            let result = if ty == OperandType::FP32 || ty == OperandType::FP64 {
                builder.ins().fneg(a)
            } else {
                builder.ins().ineg(a)
            };
            define_dest(cfg, builder, state, dest_id, result);
        }
        Instruction::Multiply64HighSI => {
            let (s0, s1) = (op.get_source(0), op.get_source(1));
            let a = resolve_operand(cfg, builder, state, s0);
            let b = resolve_operand(cfg, builder, state, s1);
            let result = builder.ins().smulhi(a, b);
            define_dest(cfg, builder, state, dest_id, result);
        }
        Instruction::Multiply64HighUI => {
            let (s0, s1) = (op.get_source(0), op.get_source(1));
            let a = resolve_operand(cfg, builder, state, s0);
            let b = resolve_operand(cfg, builder, state, s1);
            let result = builder.ins().umulhi(a, b);
            define_dest(cfg, builder, state, dest_id, result);
        }

        // -- Bitwise --------------------------------------------------------
        Instruction::BitwiseAnd => {
            let (s0, s1) = (op.get_source(0), op.get_source(1));
            let a = resolve_operand(cfg, builder, state, s0);
            let b = resolve_operand(cfg, builder, state, s1);
            let result = builder.ins().band(a, b);
            define_dest(cfg, builder, state, dest_id, result);
        }
        Instruction::BitwiseOr => {
            let (s0, s1) = (op.get_source(0), op.get_source(1));
            let a = resolve_operand(cfg, builder, state, s0);
            let b = resolve_operand(cfg, builder, state, s1);
            let result = builder.ins().bor(a, b);
            define_dest(cfg, builder, state, dest_id, result);
        }
        Instruction::BitwiseExclusiveOr => {
            let (s0, s1) = (op.get_source(0), op.get_source(1));
            let a = resolve_operand(cfg, builder, state, s0);
            let b = resolve_operand(cfg, builder, state, s1);
            let result = builder.ins().bxor(a, b);
            define_dest(cfg, builder, state, dest_id, result);
        }
        Instruction::BitwiseNot => {
            let s0 = op.get_source(0);
            let a = resolve_operand(cfg, builder, state, s0);
            let result = builder.ins().bnot(a);
            define_dest(cfg, builder, state, dest_id, result);
        }

        // -- Shifts ---------------------------------------------------------
        Instruction::ShiftLeft => {
            let (s0, s1) = (op.get_source(0), op.get_source(1));
            let a = resolve_operand(cfg, builder, state, s0);
            let result = if is_const_zero(cfg, s1) {
                a
            } else {
                let b = resolve_operand(cfg, builder, state, s1);
                builder.ins().ishl(a, b)
            };
            define_dest(cfg, builder, state, dest_id, result);
        }
        Instruction::ShiftRightSI => {
            let (s0, s1) = (op.get_source(0), op.get_source(1));
            let a = resolve_operand(cfg, builder, state, s0);
            let result = if is_const_zero(cfg, s1) {
                a
            } else {
                let b = resolve_operand(cfg, builder, state, s1);
                builder.ins().sshr(a, b)
            };
            define_dest(cfg, builder, state, dest_id, result);
        }
        Instruction::ShiftRightUI => {
            let (s0, s1) = (op.get_source(0), op.get_source(1));
            let a = resolve_operand(cfg, builder, state, s0);
            let result = if is_const_zero(cfg, s1) {
                a
            } else {
                let b = resolve_operand(cfg, builder, state, s1);
                builder.ins().ushr(a, b)
            };
            define_dest(cfg, builder, state, dest_id, result);
        }
        Instruction::RotateRight => {
            let (s0, s1) = (op.get_source(0), op.get_source(1));
            let a = resolve_operand(cfg, builder, state, s0);
            let result = if is_const_zero(cfg, s1) {
                a
            } else {
                let b = resolve_operand(cfg, builder, state, s1);
                builder.ins().rotr(a, b)
            };
            define_dest(cfg, builder, state, dest_id, result);
        }

        // -- Extensions -----------------------------------------------------
        Instruction::SignExtend8 => {
            lower_sign_extend(cfg, builder, state, op, dest_id, 8)?;
        }
        Instruction::SignExtend16 => {
            lower_sign_extend(cfg, builder, state, op, dest_id, 16)?;
        }
        Instruction::SignExtend32 => {
            lower_sign_extend(cfg, builder, state, op, dest_id, 32)?;
        }
        Instruction::ZeroExtend8 => {
            lower_zero_extend(cfg, builder, state, op, dest_id, 8)?;
        }
        Instruction::ZeroExtend16 => {
            lower_zero_extend(cfg, builder, state, op, dest_id, 16)?;
        }
        Instruction::ZeroExtend32 => {
            lower_zero_extend(cfg, builder, state, op, dest_id, 32)?;
        }

        // -- Conversions ----------------------------------------------------
        Instruction::ConvertI64ToI32 => {
            let s0 = op.get_source(0);
            let a = resolve_operand(cfg, builder, state, s0);
            // `ireduce` requires a source strictly wider than the target; if the
            // value is already 32-bit (the convert is a no-op), pass it through.
            let result = if builder.func.dfg.value_type(a) == types::I32 {
                a
            } else {
                builder.ins().ireduce(types::I32, a)
            };
            define_dest(cfg, builder, state, dest_id, result);
        }
        Instruction::ConvertToFP => {
            let s0 = op.get_source(0);
            let a = resolve_operand(cfg, builder, state, s0);
            let dest_ty = if dest_id.is_none() {
                types::F64
            } else {
                to_cl_type(cfg.operand(dest_id).ty)
            };
            let src_ty = builder.func.dfg.value_type(a);
            let result = match (src_ty, dest_ty) {
                (types::F32, types::F64) => builder.ins().fpromote(types::F64, a),
                (types::F64, types::F32) => builder.ins().fdemote(types::F32, a),
                (s, d) if s == d => a,
                _ => builder.ins().fcvt_from_sint(dest_ty, a),
            };
            define_dest(cfg, builder, state, dest_id, result);
        }
        Instruction::ConvertToFPUI => {
            let s0 = op.get_source(0);
            let a = resolve_operand(cfg, builder, state, s0);
            let dest_ty = if dest_id.is_none() {
                types::F64
            } else {
                to_cl_type(cfg.operand(dest_id).ty)
            };
            let result = builder.ins().fcvt_from_uint(dest_ty, a);
            define_dest(cfg, builder, state, dest_id, result);
        }
        Instruction::ConvertToSIntSat => {
            let a = resolve_operand(cfg, builder, state, op.get_source(0));
            let dest_ty = to_cl_type(cfg.operand(dest_id).ty);
            // `fcvt_to_sint_sat` truncates toward zero, clamps out-of-range to
            // INT_MIN/MAX, and maps NaN -> 0 -- exactly AArch64 `FCVTZS`.
            let result = builder.ins().fcvt_to_sint_sat(dest_ty, a);
            define_dest(cfg, builder, state, dest_id, result);
        }
        Instruction::ConvertToUIntSat => {
            let a = resolve_operand(cfg, builder, state, op.get_source(0));
            let dest_ty = to_cl_type(cfg.operand(dest_id).ty);
            // `fcvt_to_uint_sat` clamps to 0..=UINT_MAX and maps NaN -> 0 -- `FCVTZU`.
            let result = builder.ins().fcvt_to_uint_sat(dest_ty, a);
            define_dest(cfg, builder, state, dest_id, result);
        }
        Instruction::FpRound => {
            let a = resolve_operand(cfg, builder, state, op.get_source(0));
            // Source 1 is the rounding-mode selector constant.
            let mode = cfg.operand(op.get_source(1)).value;
            let result = lower_fp_round(builder, a, mode, state.has_round);
            define_dest(cfg, builder, state, dest_id, result);
        }

        // -- Misc -----------------------------------------------------------
        Instruction::ByteSwap => {
            let s0 = op.get_source(0);
            let a = resolve_operand(cfg, builder, state, s0);
            let result = builder.ins().bswap(a);
            define_dest(cfg, builder, state, dest_id, result);
        }
        Instruction::CountLeadingZeros => {
            let s0 = op.get_source(0);
            let a = resolve_operand(cfg, builder, state, s0);
            let result = builder.ins().clz(a);
            define_dest(cfg, builder, state, dest_id, result);
        }

        // -- Copy -----------------------------------------------------------
        Instruction::Copy => {
            let s0 = op.get_source(0);
            let val = resolve_operand(cfg, builder, state, s0);
            define_dest(cfg, builder, state, dest_id, val);
        }

        // -- Compare --------------------------------------------------------
        Instruction::Compare => {
            lower_compare(cfg, builder, state, op, dest_id)?;
        }

        // -- Conditional select ---------------------------------------------
        Instruction::ConditionalSelect => {
            // sources: [cond, true_val, false_val]
            let cond = resolve_operand(cfg, builder, state, op.get_source(0));
            let true_val = resolve_operand(cfg, builder, state, op.get_source(1));
            let false_val = resolve_operand(cfg, builder, state, op.get_source(2));
            let result = builder.ins().select(cond, true_val, false_val);
            define_dest(cfg, builder, state, dest_id, result);
        }

        // -- Memory ---------------------------------------------------------
        Instruction::Load => {
            let s0 = op.get_source(0); // address
            let addr = resolve_operand(cfg, builder, state, s0);
            let dest_ty = if dest_id.is_none() {
                types::I64
            } else {
                to_cl_type(cfg.operand(dest_id).ty)
            };
            let result = builder.ins().load(dest_ty, MemFlags::new(), addr, 0);
            define_dest(cfg, builder, state, dest_id, result);
        }
        Instruction::Load8 => {
            let s0 = op.get_source(0);
            let addr = resolve_operand(cfg, builder, state, s0);
            let result = builder.ins().load(types::I8, MemFlags::new(), addr, 0);
            let extended = builder.ins().uextend(types::I32, result);
            define_dest(cfg, builder, state, dest_id, extended);
        }
        Instruction::Load16 => {
            let s0 = op.get_source(0);
            let addr = resolve_operand(cfg, builder, state, s0);
            let result = builder.ins().load(types::I16, MemFlags::new(), addr, 0);
            let extended = builder.ins().uextend(types::I32, result);
            define_dest(cfg, builder, state, dest_id, extended);
        }
        Instruction::Store => {
            let s0 = op.get_source(0); // address
            let s1 = op.get_source(1); // value
            let addr = resolve_operand(cfg, builder, state, s0);
            let val = resolve_operand(cfg, builder, state, s1);
            builder.ins().store(MemFlags::new(), val, addr, 0);
        }
        Instruction::Store8 => {
            let s0 = op.get_source(0);
            let s1 = op.get_source(1);
            let addr = resolve_operand(cfg, builder, state, s0);
            let val = resolve_operand(cfg, builder, state, s1);
            let truncated = builder.ins().ireduce(types::I8, val);
            builder.ins().store(MemFlags::new(), truncated, addr, 0);
        }
        Instruction::Store16 => {
            let s0 = op.get_source(0);
            let s1 = op.get_source(1);
            let addr = resolve_operand(cfg, builder, state, s0);
            let val = resolve_operand(cfg, builder, state, s1);
            let truncated = builder.ins().ireduce(types::I16, val);
            builder.ins().store(MemFlags::new(), truncated, addr, 0);
        }
        Instruction::StackAlloc => {
            // Emit a stack slot and return its address.
            let s0 = op.get_source(0); // size
            let size_operand = cfg.operand(s0);
            #[allow(clippy::cast_possible_truncation)]
            let size = if size_operand.kind == OperandKind::Constant {
                size_operand.value as u32
            } else {
                16 // default allocation size
            };
            let slot = builder.create_sized_stack_slot(cranelift_codegen::ir::StackSlotData::new(
                cranelift_codegen::ir::StackSlotKind::ExplicitSlot,
                size,
                0,
            ));
            let result = builder.ins().stack_addr(types::I64, slot, 0);
            define_dest(cfg, builder, state, dest_id, result);
        }
        Instruction::MemoryBarrier => {
            builder.ins().fence();
        }
        Instruction::CompilerBarrier => {
            // Both keep Cranelift from moving or merging memory accesses across
            // them, but `sequence_point` emits no machine code. That is enough only
            // where the host itself keeps the order, as x86 TSO does.
            if cfg!(target_arch = "x86_64") {
                builder.ins().sequence_point();
            } else {
                builder.ins().fence();
            }
        }

        // -- Control flow ---------------------------------------------------
        Instruction::BranchIf => {
            lower_branch_if(cfg, builder, state, op, block_id)?;
        }
        Instruction::Return => {
            let sync = state.take_sync_point(op_id);
            if op.sources.is_empty() {
                flush_guest_registers(builder, state, sync.flush);
                emit_check_fp_mode_exit(builder, state);
                builder.ins().return_(&[]);
            } else {
                let s0 = op.get_source(0);
                let val = resolve_operand(cfg, builder, state, s0);
                flush_guest_registers(builder, state, sync.flush);
                let is_stopped = returns_to_zero(cfg, op);
                let is_cold = is_stopped && block_id != cfg.entry();
                if is_cold {
                    mark_current_block_cold(builder);
                }
                emit_check_fp_mode_exit(builder, state);
                if is_cold {
                    // The check may have started a new block.
                    mark_current_block_cold(builder);
                }
                if !is_stopped
                    && cfg!(target_arch = "x86_64")
                    && cctx.options.contains(CompilerOptions::GUEST_ABI)
                    && cctx.options.contains(CompilerOptions::OPTIMIZE)
                {
                    if let Some(ctx_ptr) = state.ctx_ptr {
                        let is_a64 = cctx.options.contains(CompilerOptions::A64_GUEST);
                        let target_const = {
                            let opnd = cfg.operand(s0);
                            (opnd.kind == OperandKind::Constant).then_some(opnd.value)
                        };
                        emit_fast_table_tail_chain(
                            builder,
                            state,
                            ctx_ptr,
                            val,
                            target_const,
                            is_a64,
                        );
                        return Ok(());
                    }
                }
                builder.ins().return_(&[val]);
            }
        }
        Instruction::Call => {
            lower_call(cctx, cfg, builder, state, op, op_id, dest_id)?;
        }
        Instruction::GuestCall => {
            lower_guest_call(cfg, builder, state, op, op_id)?;
        }
        Instruction::GuestReturn => {
            lower_guest_return(cctx, builder, state, op, op_id);
        }
        Instruction::Tailcall => {
            // Lower as a regular call followed by return for now.
            // True tail calls require Cranelift tail-call support.
            // The call wrote every changed register back (see `call_effect`).
            lower_call(cctx, cfg, builder, state, op, op_id, dest_id)?;
            if let Some(val) = state.get_cached_value(dest_id.index()) {
                builder.ins().return_(&[val]);
            } else {
                builder.ins().return_(&[]);
            }
        }

        // -- Argument / memory-base loading ---------------------------------
        Instruction::LoadArgument => {
            // Already bound in `analyze_and_setup_entry`.
            if !dest_id.is_none() && !state.is_direct_local(dest_id.index()) {
                let dest_operand = cfg.operand(dest_id);
                let cl_ty = to_cl_type(dest_operand.ty);
                let var = state.get_or_create_var(dest_id, cl_ty, builder);
                let val = builder.use_var(var);
                state.set_cached_value(dest_id.index(), val);
            }
        }
        Instruction::LoadContextReadonly => {
            let off_op = cfg.operand(op.get_source(0));
            let dest_ty = if dest_id.is_none() {
                types::I64
            } else {
                to_cl_type(cfg.operand(dest_id).ty)
            };
            let result = if let Some(ctx_ptr) = state.ctx_ptr {
                let off = i32::try_from(off_op.value).expect("context offset fits in i32");
                builder
                    .ins()
                    .load(dest_ty, MemFlags::trusted().with_readonly(), ctx_ptr, off)
            } else {
                builder.ins().iconst(dest_ty, 0)
            };
            define_dest(cfg, builder, state, dest_id, result);
        }
        Instruction::LoadMemoryBase => {
            let val = state
                .memory_base
                .unwrap_or_else(|| builder.ins().iconst(types::I64, 0));
            define_dest(cfg, builder, state, dest_id, val);
        }

        // -- Compare-and-swap & read-modify-write (atomics) ----------------
        Instruction::CompareAndSwap
        | Instruction::CompareAndSwap16
        | Instruction::CompareAndSwap8 => {
            lower_compare_and_swap(cfg, builder, state, op, inst, dest_id)?;
        }
        Instruction::AtomicRmw | Instruction::AtomicRmw16 | Instruction::AtomicRmw8 => {
            lower_atomic_rmw(cfg, builder, state, op, inst, dest_id)?;
        }

        // -- Vector operations ----------------------------------------------
        Instruction::VectorZero => {
            // An all-zero V128 (broadcast a zero byte across all 16 lanes).
            let zero = builder.ins().iconst(types::I8, 0);
            let result = builder.ins().splat(types::I8X16, zero);
            define_dest(cfg, builder, state, dest_id, result);
        }
        Instruction::VectorOne => {
            // An all-ones V128 (broadcast 0xFF across all 16 byte lanes).
            let ones = builder.ins().iconst(types::I8, 0xFF);
            let result = builder.ins().splat(types::I8X16, ones);
            define_dest(cfg, builder, state, dest_id, result);
        }
        Instruction::VectorCreateScalar => {
            // Scalar -> vector with the scalar in lane 0 (rest zero).
            let scalar = resolve_operand(cfg, builder, state, op.get_source(0));
            let scalar_ty = cfg.operand(op.get_source(0)).ty;
            let vec = builder
                .ins()
                .scalar_to_vector(laned_type(scalar_ty), scalar);
            let result = vec_bitcast(builder, types::I8X16, vec);
            define_dest(cfg, builder, state, dest_id, result);
        }
        Instruction::VectorExtract => {
            // Extract lane `index` (units of the destination scalar width).
            let vec = resolve_operand(cfg, builder, state, op.get_source(0));
            let index = lane_index(cfg, op.get_source(1));
            let dest_ty = cfg.operand(dest_id).ty;
            let laned = vec_bitcast(builder, laned_type(dest_ty), vec);
            let result = builder.ins().extractlane(laned, index);
            define_dest(cfg, builder, state, dest_id, result);
        }
        Instruction::VectorExtract16 | Instruction::VectorExtract8 => {
            // Extract a 16- or 8-bit lane, zero-extended into the I32 destination.
            let vec_ty = if inst == Instruction::VectorExtract16 {
                types::I16X8
            } else {
                types::I8X16
            };
            let vec = resolve_operand(cfg, builder, state, op.get_source(0));
            let index = lane_index(cfg, op.get_source(1));
            let laned = vec_bitcast(builder, vec_ty, vec);
            let lane = builder.ins().extractlane(laned, index);
            let result = builder.ins().uextend(types::I32, lane);
            define_dest(cfg, builder, state, dest_id, result);
        }
        Instruction::VectorInsert => {
            // Insert a scalar into lane `index` (units of the scalar width).
            let vec = resolve_operand(cfg, builder, state, op.get_source(0));
            let value = resolve_operand(cfg, builder, state, op.get_source(1));
            let value_ty = cfg.operand(op.get_source(1)).ty;
            let index = lane_index(cfg, op.get_source(2));
            let laned = vec_bitcast(builder, laned_type(value_ty), vec);
            let inserted = builder.ins().insertlane(laned, value, index);
            let result = vec_bitcast(builder, types::I8X16, inserted);
            define_dest(cfg, builder, state, dest_id, result);
        }
        Instruction::VectorInsert16 | Instruction::VectorInsert8 => {
            // Insert the low 16/8 bits of an I32 value into a lane.
            let (narrow_ty, vec_ty) = if inst == Instruction::VectorInsert16 {
                (types::I16, types::I16X8)
            } else {
                (types::I8, types::I8X16)
            };
            let vec = resolve_operand(cfg, builder, state, op.get_source(0));
            let value = resolve_operand(cfg, builder, state, op.get_source(1));
            let index = lane_index(cfg, op.get_source(2));
            let narrowed = builder.ins().ireduce(narrow_ty, value);
            let laned = vec_bitcast(builder, vec_ty, vec);
            let inserted = builder.ins().insertlane(laned, narrowed, index);
            let result = vec_bitcast(builder, types::I8X16, inserted);
            define_dest(cfg, builder, state, dest_id, result);
        }
        Instruction::VectorZeroUpper64 | Instruction::VectorZeroUpper96 => {
            // Keep lane 0 (the low 64 or 32 bits) and zero the rest.
            let laned_ty = if inst == Instruction::VectorZeroUpper64 {
                types::F64X2
            } else {
                types::F32X4
            };
            let vec = resolve_operand(cfg, builder, state, op.get_source(0));
            let result = keep_lane0(builder, laned_ty, vec);
            define_dest(cfg, builder, state, dest_id, result);
        }

        // -- Register allocator internals -----------------------------------
        Instruction::Phi | Instruction::Spill | Instruction::SpillArg | Instruction::Fill => {
            // Phi is handled by Cranelift's SSA construction (block params).
            // Spill/Fill are register allocator concerns handled by Cranelift.
            if !op.sources.is_empty() && !dest_id.is_none() {
                let val = resolve_operand(cfg, builder, state, op.get_source(0));
                define_dest(cfg, builder, state, dest_id, val);
            }
        }
        Instruction::Clobber => {
            // No-op: Cranelift manages clobbers internally.
        }

        // -- Context load/store (guest CPU state) ---------------------------
        Instruction::LoadFromContext | Instruction::StoreToContext => {
            // These are lowered as memory operations against the context
            // pointer (first function argument). For now, treated as no-ops
            // since the full context handling requires M2.8 (CPU state mgmt).
        }

        // -- Extended (intrinsic) instructions ------------------------------
        Instruction::Extended => {
            lower_intrinsic(cfg, builder, state, op, dest_id)?;
        }
    }

    Ok(())
}

// ---------------------------------------------------------------------------
// Instruction-specific lowering helpers
// ---------------------------------------------------------------------------

/// Lower an `Extended` (intrinsic) operation to native Cranelift IR or a
/// bit-exact `extern "C"` helper call. Returns [`CodeGenError::UnsupportedIntrinsic`]
/// if an unmapped intrinsic is encountered rather than silently passing through
/// operands.
fn lower_intrinsic(
    cfg: &crate::translation::ControlFlowGraph,
    builder: &mut FunctionBuilder,
    state: &mut CodeGenState,
    op: &crate::intermediate_repr::OperationData,
    dest_id: OperandId,
) -> Result<(), CodeGenError> {
    // Handle ARM64 FPSR system-register intrinsics first because `MRS_FPSR` has
    // 0 sources and `MSR_FPSR` has no destination.
    let base_opcode = Intrinsic::from_raw(op.intrinsic.opcode());
    if base_opcode == Intrinsic::ARM64_MRS_FPSR {
        if !dest_id.is_none() {
            let zero = builder.ins().iconst(types::I32, 0);
            define_dest(cfg, builder, state, dest_id, zero);
        }
        return Ok(());
    }
    if base_opcode == Intrinsic::ARM64_MSR_FPSR {
        return Ok(());
    }

    if dest_id.is_none() || op.sources.is_empty() {
        return Ok(());
    }

    // The packed integer compare intrinsics operate on a specific lane width:
    // `PCMPEQ*` (equal) and `PCMPGT*` (signed greater-than, the TBL index range
    // check and CMGT/CMLT NEON forms).
    let cmp_lane = match op.intrinsic {
        Intrinsic::X86_PCMPEQB => Some((types::I8X16, IntCC::Equal)),
        Intrinsic::X86_PCMPEQW => Some((types::I16X8, IntCC::Equal)),
        Intrinsic::X86_PCMPEQD => Some((types::I32X4, IntCC::Equal)),
        Intrinsic::X86_PCMPEQQ => Some((types::I64X2, IntCC::Equal)),
        Intrinsic::X86_PCMPGTB => Some((types::I8X16, IntCC::SignedGreaterThan)),
        Intrinsic::X86_PCMPGTW => Some((types::I16X8, IntCC::SignedGreaterThan)),
        Intrinsic::X86_PCMPGTD => Some((types::I32X4, IntCC::SignedGreaterThan)),
        Intrinsic::X86_PCMPGTQ => Some((types::I64X2, IntCC::SignedGreaterThan)),
        _ => None,
    };
    if let Some((lane_ty, cc)) = cmp_lane {
        let a = resolve_operand(cfg, builder, state, op.get_source(0));
        let b = resolve_operand(cfg, builder, state, op.get_source(1));
        let (a, b) = (
            vec_bitcast(builder, lane_ty, a),
            vec_bitcast(builder, lane_ty, b),
        );
        // Vector `icmp` yields an all-ones / all-zeros mask per lane, matching
        // `PCMPEQ`/`PCMPGT` (and AArch64 `CMEQ`/`CMGT`). Reinterpret it back to
        // the `I8X16` register representation.
        let mask = builder.ins().icmp(cc, a, b);
        let result = vec_bitcast(builder, types::I8X16, mask);
        define_dest(cfg, builder, state, dest_id, result);
        return Ok(());
    }

    // MOVLHPS builds a 128-bit vector from the low 64 bits of two operands:
    // `dst = [src0.low64, src1.low64]` -- the primitive `x86_get_elements` uses
    // to construct vector constants/immediates.
    if op.intrinsic == Intrinsic::X86_MOVLHPS {
        let result = unpack(builder, state, cfg, op, types::I64X2, 1, 0);
        define_dest(cfg, builder, state, dest_id, result);
        return Ok(());
    }

    // The bitwise intrinsics act on the whole 128-bit register (`I8X16`).
    let bitwise = matches!(
        op.intrinsic,
        Intrinsic::X86_PAND | Intrinsic::X86_POR | Intrinsic::X86_PXOR | Intrinsic::X86_PANDN
    );
    if bitwise {
        let a = resolve_operand(cfg, builder, state, op.get_source(0));
        let b = resolve_operand(cfg, builder, state, op.get_source(1));
        let result = match op.intrinsic {
            Intrinsic::X86_PAND => builder.ins().band(a, b),
            Intrinsic::X86_POR => builder.ins().bor(a, b),
            Intrinsic::X86_PXOR => builder.ins().bxor(a, b),
            // PANDN(a, b) = (NOT a) AND b == `band_not(b, a)` (`b & ~a`).
            _ => builder.ins().band_not(b, a),
        };
        define_dest(cfg, builder, state, dest_id, result);
        return Ok(());
    }

    // Packed integer add / subtract / multiply at the lane width (`PADD*` / `PSUB*` / `PMULL*`).
    let addsubmul = match op.intrinsic {
        Intrinsic::X86_PADDB | Intrinsic::X86_PSUBB => Some(types::I8X16),
        Intrinsic::X86_PADDW | Intrinsic::X86_PSUBW | Intrinsic::X86_PMULLW => Some(types::I16X8),
        Intrinsic::X86_PADDD | Intrinsic::X86_PSUBD | Intrinsic::X86_PMULLD => Some(types::I32X4),
        Intrinsic::X86_PADDQ | Intrinsic::X86_PSUBQ => Some(types::I64X2),
        _ => None,
    };
    if let Some(lane_ty) = addsubmul {
        let a = resolve_operand(cfg, builder, state, op.get_source(0));
        let b = resolve_operand(cfg, builder, state, op.get_source(1));
        let (a, b) = (
            vec_bitcast(builder, lane_ty, a),
            vec_bitcast(builder, lane_ty, b),
        );
        let r = match op.intrinsic {
            Intrinsic::X86_PADDB
            | Intrinsic::X86_PADDW
            | Intrinsic::X86_PADDD
            | Intrinsic::X86_PADDQ => builder.ins().iadd(a, b),
            Intrinsic::X86_PMULLW | Intrinsic::X86_PMULLD => builder.ins().imul(a, b),
            _ => builder.ins().isub(a, b),
        };
        let result = vec_bitcast(builder, types::I8X16, r);
        define_dest(cfg, builder, state, dest_id, result);
        return Ok(());
    }

    // PBLENDVB: per-byte select using sign bit (bit 7) of mask lane.
    if op.intrinsic == Intrinsic::X86_PBLENDVB {
        lower_fp_blendv(cfg, builder, state, op, dest_id, types::I8X16, 7);
        return Ok(());
    }

    // Packed move with zero/sign extend (`PMOVZX*` / `PMOVSX*`).
    let widen = match op.intrinsic {
        Intrinsic::X86_PMOVZXBW => Some((types::I8X16, false)),
        Intrinsic::X86_PMOVZXWD => Some((types::I16X8, false)),
        Intrinsic::X86_PMOVZXDQ => Some((types::I32X4, false)),
        Intrinsic::X86_PMOVSXBW => Some((types::I8X16, true)),
        Intrinsic::X86_PMOVSXWD => Some((types::I16X8, true)),
        Intrinsic::X86_PMOVSXDQ => Some((types::I32X4, true)),
        _ => None,
    };
    if let Some((src_ty, signed)) = widen {
        let a = resolve_operand(cfg, builder, state, op.get_source(0));
        let a = vec_bitcast(builder, src_ty, a);
        let widened = if signed {
            builder.ins().swiden_low(a)
        } else {
            builder.ins().uwiden_low(a)
        };
        let result = vec_bitcast(builder, types::I8X16, widened);
        define_dest(cfg, builder, state, dest_id, result);
        return Ok(());
    }

    // Packed shift by a scalar count (`PSLL*`/`PSRL*`/`PSRA*`).
    let packed_shift = match op.intrinsic {
        Intrinsic::X86_PSLLW => Some((types::I16X8, PackedShiftKind::Left)),
        Intrinsic::X86_PSLLD => Some((types::I32X4, PackedShiftKind::Left)),
        Intrinsic::X86_PSLLQ => Some((types::I64X2, PackedShiftKind::Left)),
        Intrinsic::X86_PSRLW => Some((types::I16X8, PackedShiftKind::LogicalRight)),
        Intrinsic::X86_PSRLD => Some((types::I32X4, PackedShiftKind::LogicalRight)),
        Intrinsic::X86_PSRLQ => Some((types::I64X2, PackedShiftKind::LogicalRight)),
        Intrinsic::X86_PSRAW => Some((types::I16X8, PackedShiftKind::ArithRight)),
        Intrinsic::X86_PSRAD => Some((types::I32X4, PackedShiftKind::ArithRight)),
        _ => None,
    };
    if let Some((lane_ty, kind)) = packed_shift {
        let result = lower_packed_shift(cfg, builder, state, op, lane_ty, kind);
        define_dest(cfg, builder, state, dest_id, result);
        return Ok(());
    }

    // Scalar move to a general register (`MOVD`/`MOVQ`; C# `X86Cvtsi2si`).
    if op.intrinsic == Intrinsic::X86_CVTSI2SI {
        let a = resolve_operand(cfg, builder, state, op.get_source(0));
        let lane_ty = if cfg.operand(dest_id).ty == OperandType::I64 {
            types::I64X2
        } else {
            types::I32X4
        };
        let av = vec_bitcast(builder, lane_ty, a);
        let result = builder.ins().extractlane(av, 0);
        define_dest(cfg, builder, state, dest_id, result);
        return Ok(());
    }

    // Packed f32 -> f64 widen (`CVTPS2PD`).
    if op.intrinsic == Intrinsic::X86_CVTPS2PD {
        let a = resolve_operand(cfg, builder, state, op.get_source(0));
        let x = vec_bitcast(builder, types::F32X4, a);
        let f = builder.ins().fvpromote_low(x);
        let result = vec_bitcast(builder, types::I8X16, f);
        define_dest(cfg, builder, state, dest_id, result);
        return Ok(());
    }

    // Packed f64 -> f32 narrow (`CVTPD2PS`): demote 2 f64 lanes into low 2 f32 lanes,
    // zeroing upper 2 f32 lanes per x86 semantics.
    if op.intrinsic == Intrinsic::X86_CVTPD2PS {
        let a = resolve_operand(cfg, builder, state, op.get_source(0));
        let av = vec_bitcast(builder, types::F64X2, a);
        let f0 = builder.ins().extractlane(av, 0);
        let f1 = builder.ins().extractlane(av, 1);
        let d0 = builder.ins().fdemote(types::F32, f0);
        let d1 = builder.ins().fdemote(types::F32, f1);
        let z = builder.ins().f32const(0.0f32);
        let zv = builder.ins().splat(types::F32X4, z);
        let r = builder.ins().insertlane(zv, d0, 0);
        let r = builder.ins().insertlane(r, d1, 1);
        let result = vec_bitcast(builder, types::I8X16, r);
        define_dest(cfg, builder, state, dest_id, result);
        return Ok(());
    }

    // Scalar signed int32/int64 -> f64 (`CVTSI2SD`): convert src1 to f64 in lane 0,
    // preserving lane 1 from src0.
    if op.intrinsic == Intrinsic::X86_CVTSI2SD {
        let base = resolve_operand(cfg, builder, state, op.get_source(0));
        let iv = resolve_operand(cfg, builder, state, op.get_source(1));
        let f = builder.ins().fcvt_from_sint(types::F64, iv);
        let basef = vec_bitcast(builder, types::F64X2, base);
        let res = builder.ins().insertlane(basef, f, 0);
        let result = vec_bitcast(builder, types::I8X16, res);
        define_dest(cfg, builder, state, dest_id, result);
        return Ok(());
    }

    // Scalar f64 or f32 -> integer (`CVTSD2SI` / `CVTSS2SI`): lane 0, rounded
    // to nearest-even with x86 integer indefinite (`iN::MIN`) for NaN / out-of-range.
    if matches!(
        op.intrinsic,
        Intrinsic::X86_CVTSD2SI | Intrinsic::X86_CVTSS2SI
    ) {
        let a = resolve_operand(cfg, builder, state, op.get_source(0));
        let x = if op.intrinsic == Intrinsic::X86_CVTSD2SI {
            let av = vec_bitcast(builder, types::F64X2, a);
            builder.ins().extractlane(av, 0)
        } else {
            let av = vec_bitcast(builder, types::F32X4, a);
            let f32_lane = builder.ins().extractlane(av, 0);
            // Exact promotion to f64 preserves all values, infinities, NaNs, and
            // ties-to-even rounding behaviour.
            builder.ins().fpromote(types::F64, f32_lane)
        };
        let r = builder.ins().nearest(x);
        let wide = cfg.operand(dest_id).ty == OperandType::I64;
        #[allow(clippy::cast_precision_loss)]
        let (int_ty, lo_c, hi_c, indef_c) = if wide {
            (types::I64, i64::MIN as f64, -(i64::MIN as f64), i64::MIN)
        } else {
            (
                types::I32,
                f64::from(i32::MIN),
                -f64::from(i32::MIN),
                i64::from(i32::MIN),
            )
        };
        let i = builder.ins().fcvt_to_sint_sat(int_ty, r);
        let lo = builder.ins().f64const(lo_c);
        let hi = builder.ins().f64const(hi_c);
        let ge = builder.ins().fcmp(FloatCC::GreaterThanOrEqual, r, lo);
        let lt = builder.ins().fcmp(FloatCC::LessThan, r, hi);
        let ok = builder.ins().band(ge, lt);
        let indef = builder.ins().iconst(int_ty, indef_c);
        let result = builder.ins().select(ok, i, indef);
        define_dest(cfg, builder, state, dest_id, result);
        return Ok(());
    }

    // Packed integer min/max at the lane width (`PMAX*`/`PMIN*`, signed and
    // unsigned) -- the NEON SMAX/SMIN/UMAX/UMIN vector forms.
    let minmax = match op.intrinsic {
        Intrinsic::X86_PMAXSB | Intrinsic::X86_PMINSB => Some((types::I8X16, true)),
        Intrinsic::X86_PMAXSW | Intrinsic::X86_PMINSW => Some((types::I16X8, true)),
        Intrinsic::X86_PMAXSD | Intrinsic::X86_PMINSD => Some((types::I32X4, true)),
        Intrinsic::X86_PMAXUB | Intrinsic::X86_PMINUB => Some((types::I8X16, false)),
        Intrinsic::X86_PMAXUW | Intrinsic::X86_PMINUW => Some((types::I16X8, false)),
        Intrinsic::X86_PMAXUD | Intrinsic::X86_PMINUD => Some((types::I32X4, false)),
        _ => None,
    };
    if let Some((lane_ty, signed)) = minmax {
        let a = resolve_operand(cfg, builder, state, op.get_source(0));
        let b = resolve_operand(cfg, builder, state, op.get_source(1));
        let (a, b) = (
            vec_bitcast(builder, lane_ty, a),
            vec_bitcast(builder, lane_ty, b),
        );
        let is_max = matches!(
            op.intrinsic,
            Intrinsic::X86_PMAXSB
                | Intrinsic::X86_PMAXSW
                | Intrinsic::X86_PMAXSD
                | Intrinsic::X86_PMAXUB
                | Intrinsic::X86_PMAXUW
                | Intrinsic::X86_PMAXUD
        );
        let r = match (is_max, signed) {
            (true, true) => builder.ins().smax(a, b),
            (true, false) => builder.ins().umax(a, b),
            (false, true) => builder.ins().smin(a, b),
            (false, false) => builder.ins().umin(a, b),
        };
        let result = vec_bitcast(builder, types::I8X16, r);
        define_dest(cfg, builder, state, dest_id, result);
        return Ok(());
    }

    // Packed int32 -> f32 (`CVTDQ2PS`): per-lane signed convert, rounding to
    // nearest-even -- exactly x86 under the default MXCSR the JIT runs with.
    if op.intrinsic == Intrinsic::X86_CVTDQ2PS {
        let a = resolve_operand(cfg, builder, state, op.get_source(0));
        let ai = vec_bitcast(builder, types::I32X4, a);
        let f = builder.ins().fcvt_from_sint(types::F32X4, ai);
        let result = vec_bitcast(builder, types::I8X16, f);
        define_dest(cfg, builder, state, dest_id, result);
        return Ok(());
    }

    // Packed f32 -> int32 (`CVTPS2DQ`): round to nearest-even (default MXCSR),
    // with the x86 "integer indefinite" 0x8000_0000 for NaN / out-of-range lanes.
    if op.intrinsic == Intrinsic::X86_CVTPS2DQ {
        let a = resolve_operand(cfg, builder, state, op.get_source(0));
        let x = vec_bitcast(builder, types::F32X4, a);
        let r = builder.ins().nearest(x);
        let i = builder.ins().fcvt_to_sint_sat(types::I32X4, r);
        let lo = builder.ins().f32const(-2_147_483_648.0f32);
        let lo = builder.ins().splat(types::F32X4, lo);
        let hi = builder.ins().f32const(2_147_483_648.0f32);
        let hi = builder.ins().splat(types::F32X4, hi);
        let ge = builder.ins().fcmp(FloatCC::GreaterThanOrEqual, r, lo);
        let lt = builder.ins().fcmp(FloatCC::LessThan, r, hi);
        let ok = builder.ins().band(ge, lt);
        let indef = builder.ins().iconst(types::I32, i64::from(i32::MIN));
        let indef = builder.ins().splat(types::I32X4, indef);
        let fixed = builder.ins().bitselect(ok, i, indef);
        let result = vec_bitcast(builder, types::I8X16, fixed);
        define_dest(cfg, builder, state, dest_id, result);
        return Ok(());
    }

    // Packed / scalar FP round with an immediate mode (`ROUNDPS`/`ROUNDPD`/
    // `ROUNDSS`/`ROUNDSD`).
    let round = match op.intrinsic {
        Intrinsic::X86_ROUNDPS => Some((types::F32X4, false)),
        Intrinsic::X86_ROUNDPD => Some((types::F64X2, false)),
        Intrinsic::X86_ROUNDSS => Some((types::F32X4, true)),
        Intrinsic::X86_ROUNDSD => Some((types::F64X2, true)),
        _ => None,
    };
    if let Some((fty, scalar)) = round {
        let a = resolve_operand(cfg, builder, state, op.get_source(0));
        let av = vec_bitcast(builder, fty, a);
        let imm = intrinsic_imm(cfg, op.get_source(1));
        let value = if scalar {
            builder.ins().extractlane(av, 0)
        } else {
            av
        };
        let rounded = match imm & 3 {
            0 => builder.ins().nearest(value),
            1 => builder.ins().floor(value),
            2 => builder.ins().ceil(value),
            _ => builder.ins().trunc(value),
        };
        let res = if scalar {
            builder.ins().insertlane(av, rounded, 0)
        } else {
            rounded
        };
        let result = vec_bitcast(builder, types::I8X16, res);
        define_dest(cfg, builder, state, dest_id, result);
        return Ok(());
    }

    // FP reciprocal / reciprocal-square-root (`RCPPS`/`RCPSS`/`RSQRTPS`/`RSQRTSS`).
    let recip = match op.intrinsic {
        Intrinsic::X86_RCPPS => Some((false, false)),
        Intrinsic::X86_RCPSS => Some((true, false)),
        Intrinsic::X86_RSQRTPS => Some((false, true)),
        Intrinsic::X86_RSQRTSS => Some((true, true)),
        _ => None,
    };
    if let Some((scalar, rsqrt)) = recip {
        let fty = types::F32X4;
        let a = fp_source(cfg, builder, state, op, 0, fty, scalar);
        let one = builder.ins().f32const(1.0f32);
        let one = if scalar {
            one
        } else {
            builder.ins().splat(fty, one)
        };
        let denom = if rsqrt { builder.ins().sqrt(a) } else { a };
        let value = builder.ins().fdiv(one, denom);
        define_fp_result(cfg, builder, state, op, dest_id, fty, scalar, value);
        return Ok(());
    }

    // Scalar FP flag-producing compares (`COMISSEQ`/`GE`/`LT`, `COMISDEQ`/`GE`/`LT`).
    let comis = match op.intrinsic {
        Intrinsic::X86_COMISSEQ => Some((types::F32X4, FloatCC::UnorderedOrEqual)),
        Intrinsic::X86_COMISSGE => Some((types::F32X4, FloatCC::GreaterThanOrEqual)),
        Intrinsic::X86_COMISSLT => Some((types::F32X4, FloatCC::UnorderedOrLessThan)),
        Intrinsic::X86_COMISDEQ => Some((types::F64X2, FloatCC::UnorderedOrEqual)),
        Intrinsic::X86_COMISDGE => Some((types::F64X2, FloatCC::GreaterThanOrEqual)),
        Intrinsic::X86_COMISDLT => Some((types::F64X2, FloatCC::UnorderedOrLessThan)),
        _ => None,
    };
    if let Some((fty, cc)) = comis {
        let a = resolve_operand(cfg, builder, state, op.get_source(0));
        let b = resolve_operand(cfg, builder, state, op.get_source(1));
        let av = vec_bitcast(builder, fty, a);
        let bv = vec_bitcast(builder, fty, b);
        let a0 = builder.ins().extractlane(av, 0);
        let b0 = builder.ins().extractlane(bv, 0);
        let cmp = builder.ins().fcmp(cc, a0, b0);
        let res = builder.ins().uextend(types::I32, cmp);
        define_dest(cfg, builder, state, dest_id, res);
        return Ok(());
    }

    // Horizontal FP add (`HADDPS` / `HADDPD`): gather the even lanes of `a:b` and
    // the odd lanes of `a:b`, then add them pairwise in one vector `fadd`.
    if matches!(op.intrinsic, Intrinsic::X86_HADDPS | Intrinsic::X86_HADDPD) {
        let (fty, even, odd): (_, [u8; 16], [u8; 16]) = if op.intrinsic == Intrinsic::X86_HADDPS {
            (
                types::F32X4,
                [0, 1, 2, 3, 8, 9, 10, 11, 16, 17, 18, 19, 24, 25, 26, 27],
                [4, 5, 6, 7, 12, 13, 14, 15, 20, 21, 22, 23, 28, 29, 30, 31],
            )
        } else {
            (
                types::F64X2,
                [0, 1, 2, 3, 4, 5, 6, 7, 16, 17, 18, 19, 20, 21, 22, 23],
                [8, 9, 10, 11, 12, 13, 14, 15, 24, 25, 26, 27, 28, 29, 30, 31],
            )
        };
        let a = resolve_operand(cfg, builder, state, op.get_source(0));
        let b = resolve_operand(cfg, builder, state, op.get_source(1));
        let a8 = vec_bitcast(builder, types::I8X16, a);
        let b8 = vec_bitcast(builder, types::I8X16, b);
        let even = emit_i8x16_shuffle(builder, a8, b8, even);
        let odd = emit_i8x16_shuffle(builder, a8, b8, odd);
        let even = vec_bitcast(builder, fty, even);
        let odd = vec_bitcast(builder, fty, odd);
        let sum = builder.ins().fadd(even, odd);
        let result = vec_bitcast(builder, types::I8X16, sum);
        define_dest(cfg, builder, state, dest_id, result);
        return Ok(());
    }

    // Scalar/packed floating-point arithmetic, compare, logical and blend.
    if lower_fp_intrinsic(cfg, builder, state, op, dest_id) {
        return Ok(());
    }

    // x86 lane shuffles / unpacks / byte shifts (`SHUF*`, `PUNPCK*`, `UNPCK*`,
    // `PSHUFD`, `INSERTPS`, `PALIGNR`, `PSHUFB`, `PSRLDQ`/`PSLLDQ`).
    if lower_x86_shuffle(cfg, builder, state, op, dest_id) {
        return Ok(());
    }

    // Helper-backed crypto / CRC32 / carry-less mul / F16C intrinsics.
    if lower_helper_intrinsic(cfg, builder, state, op, dest_id) {
        return Ok(());
    }

    // ARM64 vector / FP / scalar intrinsics.
    if lower_arm64_intrinsic(cfg, builder, state, op, dest_id) {
        return Ok(());
    }

    Err(CodeGenError::UnsupportedIntrinsic(op.intrinsic))
}

/// Read the constant value of an intrinsic's immediate source operand.
fn intrinsic_imm(cfg: &crate::translation::ControlFlowGraph, idx_id: OperandId) -> u64 {
    cfg.operand(idx_id).value
}

/// Emit a native Cranelift 16-byte vector lane shuffle (`shuffle` -> single
/// `shufps`/`pshufd`/`punpck*`/`palignr`/`psrldq`/`pshufb` on `x86_64`/`ARM64`).
#[inline]
fn emit_i8x16_shuffle(builder: &mut FunctionBuilder, a: Value, b: Value, mask: [u8; 16]) -> Value {
    let imm = builder
        .func
        .dfg
        .immediates
        .push(cranelift_codegen::ir::ConstantData::from(mask.as_slice()));
    builder.ins().shuffle(a, b, imm)
}

/// Emit an all-zero `I8X16` vector constant.
#[inline]
fn emit_zero_i8x16(builder: &mut FunctionBuilder) -> Value {
    let z = builder.ins().iconst(types::I8, 0);
    builder.ins().splat(types::I8X16, z)
}

/// Lower the x86 lane shuffle / unpack / byte-shift intrinsics with native
/// Cranelift `shuffle` ops (1 hardware SSE/AVX instruction instead of 8–32
/// scalar lane extract/insert ops). Returns `true` when `op.intrinsic` was handled.
fn lower_x86_shuffle(
    cfg: &crate::translation::ControlFlowGraph,
    builder: &mut FunctionBuilder,
    state: &mut CodeGenState,
    op: &crate::intermediate_repr::OperationData,
    dest_id: OperandId,
) -> bool {
    use Intrinsic as I;
    let result = match op.intrinsic {
        // SHUFPS: r[0..2] from a, r[2..4] from b, each lane selected by 2 bits
        // of the immediate.
        I::X86_SHUFPS => {
            let a_raw = resolve_operand(cfg, builder, state, op.get_source(0));
            let b_raw = resolve_operand(cfg, builder, state, op.get_source(1));
            let a = vec_bitcast(builder, types::I8X16, a_raw);
            let b = vec_bitcast(builder, types::I8X16, b_raw);
            let imm = intrinsic_imm(cfg, op.get_source(2));
            let l0 = ((imm & 0x3) as u8) * 4;
            let l1 = (((imm >> 2) & 0x3) as u8) * 4;
            let l2 = 16 + (((imm >> 4) & 0x3) as u8) * 4;
            let l3 = 16 + (((imm >> 6) & 0x3) as u8) * 4;
            let mask = [
                l0,
                l0 + 1,
                l0 + 2,
                l0 + 3,
                l1,
                l1 + 1,
                l1 + 2,
                l1 + 3,
                l2,
                l2 + 1,
                l2 + 2,
                l2 + 3,
                l3,
                l3 + 1,
                l3 + 2,
                l3 + 3,
            ];
            emit_i8x16_shuffle(builder, a, b, mask)
        }
        // SHUFPD: r[0] from a, r[1] from b, each selected by 1 bit of the imm.
        I::X86_SHUFPD => {
            let a_raw = resolve_operand(cfg, builder, state, op.get_source(0));
            let b_raw = resolve_operand(cfg, builder, state, op.get_source(1));
            let a = vec_bitcast(builder, types::I8X16, a_raw);
            let b = vec_bitcast(builder, types::I8X16, b_raw);
            let imm = intrinsic_imm(cfg, op.get_source(2));
            let l0 = ((imm & 1) as u8) * 8;
            let l1 = 16 + (((imm >> 1) & 1) as u8) * 8;
            let mask = [
                l0,
                l0 + 1,
                l0 + 2,
                l0 + 3,
                l0 + 4,
                l0 + 5,
                l0 + 6,
                l0 + 7,
                l1,
                l1 + 1,
                l1 + 2,
                l1 + 3,
                l1 + 4,
                l1 + 5,
                l1 + 6,
                l1 + 7,
            ];
            emit_i8x16_shuffle(builder, a, b, mask)
        }
        // Interleave the low halves at the given lane width.
        I::X86_PUNPCKLBW => unpack(builder, state, cfg, op, types::I8X16, 8, 0),
        I::X86_PUNPCKLWD => unpack(builder, state, cfg, op, types::I16X8, 4, 0),
        I::X86_PUNPCKLDQ | I::X86_UNPCKLPS => unpack(builder, state, cfg, op, types::I32X4, 2, 0),
        I::X86_PUNPCKLQDQ | I::X86_UNPCKLPD => unpack(builder, state, cfg, op, types::I64X2, 1, 0),
        // Interleave the high halves at the given lane width.
        I::X86_PUNPCKHBW => unpack(builder, state, cfg, op, types::I8X16, 8, 8),
        I::X86_PUNPCKHWD => unpack(builder, state, cfg, op, types::I16X8, 4, 4),
        I::X86_PUNPCKHDQ => unpack(builder, state, cfg, op, types::I32X4, 2, 2),
        I::X86_PUNPCKHQDQ | I::X86_UNPCKHPD => unpack(builder, state, cfg, op, types::I64X2, 1, 1),
        // PSHUFD: shuffle 32-bit lanes of a single source by 8-bit imm.
        I::X86_PSHUFD => {
            let a_raw = resolve_operand(cfg, builder, state, op.get_source(0));
            let a = vec_bitcast(builder, types::I8X16, a_raw);
            let imm = intrinsic_imm(cfg, op.get_source(1));
            let l0 = ((imm & 3) as u8) * 4;
            let l1 = (((imm >> 2) & 3) as u8) * 4;
            let l2 = (((imm >> 4) & 3) as u8) * 4;
            let l3 = (((imm >> 6) & 3) as u8) * 4;
            let mask = [
                l0,
                l0 + 1,
                l0 + 2,
                l0 + 3,
                l1,
                l1 + 1,
                l1 + 2,
                l1 + 3,
                l2,
                l2 + 1,
                l2 + 2,
                l2 + 3,
                l3,
                l3 + 1,
                l3 + 2,
                l3 + 3,
            ];
            emit_i8x16_shuffle(builder, a, a, mask)
        }
        // INSERTPS: insert single 32-bit lane from b[(imm>>6)&3] into a[(imm>>4)&3],
        // then zero any lane i where (imm & (1 << i)) != 0.
        I::X86_INSERTPS => {
            let a = resolve_operand(cfg, builder, state, op.get_source(0));
            let b = resolve_operand(cfg, builder, state, op.get_source(1));
            let imm = intrinsic_imm(cfg, op.get_source(2));
            // Float lanes keep the copy inside the vector register file.
            let a32 = vec_bitcast(builder, types::F32X4, a);
            let b32 = vec_bitcast(builder, types::F32X4, b);
            let src_lane = ((imm >> 6) & 3) as u8;
            let dst_lane = ((imm >> 4) & 3) as u8;
            let val = builder.ins().extractlane(b32, src_lane);
            let mut r = builder.ins().insertlane(a32, val, dst_lane);
            let zero = builder.ins().f32const(0.0f32);
            for lane in 0..4u8 {
                if (imm & (1 << lane)) != 0 {
                    r = builder.ins().insertlane(r, zero, lane);
                }
            }
            vec_bitcast(builder, types::I8X16, r)
        }
        // PALIGNR: concatenate (a << 128) | b and right-shift by `imm` bytes.
        I::X86_PALIGNR => {
            let a_raw = resolve_operand(cfg, builder, state, op.get_source(0));
            let b_raw = resolve_operand(cfg, builder, state, op.get_source(1));
            let a8 = vec_bitcast(builder, types::I8X16, a_raw);
            let b8 = vec_bitcast(builder, types::I8X16, b_raw);
            let count = (intrinsic_imm(cfg, op.get_source(2)) & 0xff) as usize;
            if count == 0 {
                b8
            } else if count < 16 {
                let mut mask = [0u8; 16];
                for (i, slot) in mask.iter_mut().enumerate() {
                    *slot = (i + count) as u8;
                }
                emit_i8x16_shuffle(builder, b8, a8, mask)
            } else if count < 32 {
                let shift = count - 16;
                let zero = emit_zero_i8x16(builder);
                let mut mask = [16u8; 16];
                for (i, slot) in mask.iter_mut().enumerate() {
                    if i + shift < 16 {
                        *slot = (i + shift) as u8;
                    }
                }
                emit_i8x16_shuffle(builder, a8, zero, mask)
            } else {
                emit_zero_i8x16(builder)
            }
        }
        // MOVHLPS: r.low64 = b.high64, r.high64 = a.high64.
        I::X86_MOVHLPS => {
            let a_raw = resolve_operand(cfg, builder, state, op.get_source(0));
            let b_raw = resolve_operand(cfg, builder, state, op.get_source(1));
            let a8 = vec_bitcast(builder, types::I8X16, a_raw);
            let b8 = vec_bitcast(builder, types::I8X16, b_raw);
            let mask = [24, 25, 26, 27, 28, 29, 30, 31, 8, 9, 10, 11, 12, 13, 14, 15];
            emit_i8x16_shuffle(builder, a8, b8, mask)
        }
        // PSRLDQ: shift the whole 128-bit register right by `imm` bytes, zero
        // filling. PSLLDQ shifts left.
        I::X86_PSRLDQ => byte_shift(cfg, builder, state, op, true),
        I::X86_PSLLDQ => byte_shift(cfg, builder, state, op, false),
        // PSHUFB: per-byte table lookup within the 16 bytes of `x` controlled by
        // `mask`.
        I::X86_PSHUFB => {
            let x = resolve_operand(cfg, builder, state, op.get_source(0));
            let mask = resolve_operand(cfg, builder, state, op.get_source(1));
            let x8 = vec_bitcast(builder, types::I8X16, x);
            let m8 = vec_bitcast(builder, types::I8X16, mask);
            if state.has_x86_pshufb {
                builder.ins().x86_pshufb(x8, m8)
            } else {
                // `swizzle` zeroes every index above 15, where `PSHUFB` ignores
                // bits 6..4 and zeroes on bit 7: clear the ignored bits first.
                let index_bits = builder.ins().iconst(types::I8, 0x8F);
                let index_bits = builder.ins().splat(types::I8X16, index_bits);
                let index = builder.ins().band(m8, index_bits);
                builder.ins().swizzle(x8, index)
            }
        }
        _ => return false,
    };
    define_dest(cfg, builder, state, dest_id, result);
    true
}

/// Emit an ASLR-independent host helper function pointer (`host_fn_base + delta`)
/// when `ctx_ptr` is available, falling back to an immediate constant in unit tests
/// that compile standalone functions without a `NativeContext`.
fn emit_host_fn_addr(builder: &mut FunctionBuilder, state: &CodeGenState, fn_addr: u64) -> Value {
    if let Some(ctx_ptr) = state.ctx_ptr {
        let anchor = crate::instructions::native_interface::host_fn_anchor();
        let delta = i64::from_ne_bytes(fn_addr.wrapping_sub(anchor).to_ne_bytes());
        let off = i32::try_from(NativeContext::host_fn_base_offset()).unwrap_or(0);
        let base = builder
            .ins()
            .load(types::I64, MemFlags::trusted(), ctx_ptr, off);
        builder.ins().iadd_imm(base, delta)
    } else {
        #[allow(clippy::cast_possible_wrap)]
        builder.ins().iconst(types::I64, fn_addr as i64)
    }
}

/// Emit an ABI-safe indirect call to a `V128` helper function taking stack-slot
/// byte pointers (`out: *mut u8, inputs..., [imm: u32]`).
fn call_v128_helper(
    builder: &mut FunctionBuilder,
    state: &mut CodeGenState,
    fn_addr: usize,
    inputs: &[Value],
    imm: Option<u64>,
) -> Value {
    let out_slot = state.get_v128_call_slot(0, builder);
    let out_ptr = builder.ins().stack_addr(types::I64, out_slot, 0);

    let mut sig = cranelift_codegen::ir::Signature::new(state.host_call_conv);
    sig.params.push(AbiParam::new(types::I64));

    let mut args = Vec::with_capacity(1 + inputs.len() + usize::from(imm.is_some()));
    args.push(out_ptr);

    for (arg_idx, &v) in inputs.iter().enumerate() {
        let slot = state.get_v128_call_slot(1 + arg_idx, builder);
        builder.ins().stack_store(v, slot, 0);
        let ptr = builder.ins().stack_addr(types::I64, slot, 0);
        sig.params.push(AbiParam::new(types::I64));
        args.push(ptr);
    }

    if let Some(imm_val) = imm {
        sig.params.push(AbiParam::new(types::I32));
        #[allow(clippy::cast_possible_truncation)]
        args.push(builder.ins().iconst(types::I32, i64::from(imm_val as u32)));
    }

    let sig_ref = builder.import_signature(sig);
    let callee = emit_host_fn_addr(builder, state, fn_addr as u64);
    builder.ins().call_indirect(sig_ref, callee, &args);
    builder.ins().stack_load(types::I8X16, out_slot, 0)
}

/// Convert the 4 low binary16 lanes of `v` to 4 binary32 lanes (`VCVTPH2PS`),
/// quieting NaNs and keeping their payload. Every binary16 value is exactly
/// representable, so the result is independent of the host rounding and
/// flush-to-zero modes.
fn emit_half_to_single(builder: &mut FunctionBuilder, v: Value) -> Value {
    let splat = |builder: &mut FunctionBuilder, bits: i64| {
        let lane = builder.ins().iconst(types::I32, bits);
        builder.ins().splat(types::I32X4, lane)
    };

    let h = vec_bitcast(builder, types::I16X8, v);
    let h = builder.ins().uwiden_low(h);
    let magnitude_mask = splat(builder, 0x7FFF);
    let magnitude = builder.ins().band(h, magnitude_mask);
    let sign = builder.ins().bxor(h, magnitude);
    let sign = builder.ins().ishl_imm(sign, 16);
    // The binary16 exponent and fraction in their binary32 positions.
    let shifted = builder.ins().ishl_imm(magnitude, 13);

    // Normal values: rebias the exponent from 15 to 127. Infinities and NaNs get
    // the same offset twice, taking exponent 31 to 255.
    let rebias = splat(builder, (127 - 15) << 23);
    let normal = builder.ins().iadd(shifted, rebias);
    let max_finite = splat(builder, 0x7BFF);
    let is_special = builder
        .ins()
        .icmp(IntCC::SignedGreaterThan, magnitude, max_finite);
    let special_rebias = builder.ins().band(is_special, rebias);
    let normal = builder.ins().iadd(normal, special_rebias);
    let infinity = splat(builder, 0x7C00);
    let is_nan = builder
        .ins()
        .icmp(IntCC::SignedGreaterThan, magnitude, infinity);
    let quiet_bit = splat(builder, 0x0040_0000);
    let quiet = builder.ins().band(is_nan, quiet_bit);
    let normal = builder.ins().bor(normal, quiet);

    // Subnormal values (and zero): place the fraction under an implicit 2^-14 and
    // subtract it again, which is exact. Dropping the sign bit undoes the -0.0
    // that `x - x` yields when rounding toward minus infinity.
    let two_pow_m14 = splat(builder, (127 - 14) << 23);
    let with_implicit = builder.ins().iadd(shifted, two_pow_m14);
    let with_implicit = vec_bitcast(builder, types::F32X4, with_implicit);
    let implicit = vec_bitcast(builder, types::F32X4, two_pow_m14);
    let subnormal = builder.ins().fsub(with_implicit, implicit);
    let subnormal = vec_bitcast(builder, types::I32X4, subnormal);
    let abs_mask = splat(builder, 0x7FFF_FFFF);
    let subnormal = builder.ins().band(subnormal, abs_mask);

    let min_normal = splat(builder, 0x0400);
    let is_subnormal = builder
        .ins()
        .icmp(IntCC::SignedLessThan, magnitude, min_normal);
    let converted = builder.ins().bitselect(is_subnormal, subnormal, normal);
    let result = builder.ins().bor(converted, sign);
    vec_bitcast(builder, types::I8X16, result)
}

/// Convert 4 binary32 lanes of `v` to 4 binary16 lanes under the default
/// IEEE-754 FPCR (`RNE`, `FZ=0`, `DN=0`, `AHP=0`, `UFE=0`), returning the
/// 4 packed halves in the low 64 bits and the exact cumulative FPSR exception
/// bitmask (`IOC | OFC | UFC | IXC`) in 32-bit lane 2 (matching
/// `soft_float::jit::fcvtn_f32x4_to_f16x4`).
fn emit_single_to_half_rne(builder: &mut FunctionBuilder, v: Value) -> Value {
    let splat = |builder: &mut FunctionBuilder, bits: i64| {
        let lane = builder.ins().iconst(types::I32, bits);
        builder.ins().splat(types::I32X4, lane)
    };

    let bits = vec_bitcast(builder, types::I32X4, v);
    let abs_mask = splat(builder, 0x7FFF_FFFF);
    let mag = builder.ins().band(bits, abs_mask);
    // Sign bit shifted into bit 15 of each 32-bit lane.
    let sign = builder.ins().bxor(bits, mag);
    let sign = builder.ins().ushr_imm(sign, 16);

    let infinity = splat(builder, 0x7F80_0000);
    let max_norm_below_ovf = splat(builder, 0x477F_EFFF);
    let min_normal = splat(builder, 0x3880_0000);
    let max_sub = splat(builder, 0x387F_FFFF);

    // Region masks (signed I32X4 comparisons are exact because mag >= 0).
    let is_nan = builder.ins().icmp(IntCC::SignedGreaterThan, mag, infinity);
    let is_ge_ovf = builder
        .ins()
        .icmp(IntCC::SignedGreaterThan, mag, max_norm_below_ovf);
    let is_lt_inf = builder.ins().icmp(IntCC::SignedLessThan, mag, infinity);
    let is_ovf = builder.ins().band(is_ge_ovf, is_lt_inf);
    let is_sub = builder.ins().icmp(IntCC::SignedLessThan, mag, min_normal);
    let is_ge_norm = builder.ins().icmp(IntCC::SignedGreaterThan, mag, max_sub);
    let is_norm = builder.ins().band_not(is_ge_norm, is_ge_ovf);

    // Normal range: rebias by -(127 - 15) << 23 and round to nearest even.
    let rebias = splat(builder, (127 - 15) << 23);
    let unbiased = builder.ins().isub(mag, rebias);
    let lsb = builder.ins().ushr_imm(unbiased, 13);
    let one = splat(builder, 1);
    let lsb = builder.ins().band(lsb, one);
    let round_bias = splat(builder, 0x0FFF);
    let rounded = builder.ins().iadd(unbiased, round_bias);
    let rounded = builder.ins().iadd(rounded, lsb);
    let normal_half = builder.ins().ushr_imm(rounded, 13);

    // Subnormal & zero range: adding 0.5_f32 (0x3F00_0000) aligns ULP to 2^-24
    // and rounds ties to even in IEEE-754 binary32; subtracting 0.5_f32 back is
    // exact (Sterbenz's lemma) and reveals inexactness bit-for-bit.
    let half_magic_i = splat(builder, 0x3F00_0000);
    let half_magic_f = vec_bitcast(builder, types::F32X4, half_magic_i);
    let mag_f = vec_bitcast(builder, types::F32X4, mag);
    let summed_f = builder.ins().fadd(mag_f, half_magic_f);
    let summed_i = vec_bitcast(builder, types::I32X4, summed_f);
    let sub_half = builder.ins().isub(summed_i, half_magic_i);
    let recon_f = builder.ins().fsub(summed_f, half_magic_f);
    let recon_i = vec_bitcast(builder, types::I32X4, recon_f);
    let sub_diff = builder.ins().icmp(IntCC::NotEqual, recon_i, mag);
    let is_sub_inexact = builder.ins().band(is_sub, sub_diff);

    // Special values: Inf / Overflow -> 0x7C00; NaN -> 0x7E00 | payload.
    let h_inf = splat(builder, 0x7C00);
    let h_qnan = splat(builder, 0x7E00);
    let payload_mask = splat(builder, 0x01FF);
    let nan_payload = builder.ins().ushr_imm(mag, 13);
    let nan_payload = builder.ins().band(nan_payload, payload_mask);
    let nan_half = builder.ins().bor(h_qnan, nan_payload);

    let mut half_mag = builder.ins().bitselect(is_sub, sub_half, normal_half);
    half_mag = builder.ins().bitselect(is_ge_ovf, h_inf, half_mag);
    half_mag = builder.ins().bitselect(is_nan, nan_half, half_mag);
    let half_32 = builder.ins().bor(half_mag, sign);

    // Exact cumulative FPSR exception flags (IDC is never raised when FZ == 0).
    let zero = splat(builder, 0);
    let quiet_bit = splat(builder, 0x0040_0000);
    let qbit = builder.ins().band(mag, quiet_bit);
    let is_not_quiet = builder.ins().icmp(IntCC::Equal, qbit, zero);
    let is_snan = builder.ins().band(is_nan, is_not_quiet);

    let rem_mask = splat(builder, 0x1FFF);
    let norm_rem = builder.ins().band(mag, rem_mask);
    let norm_rem_nz = builder.ins().icmp(IntCC::NotEqual, norm_rem, zero);
    let is_norm_inexact = builder.ins().band(is_norm, norm_rem_nz);

    let ioc_bits = splat(builder, i64::from(crate::state::Fpsr::IOC.bits()));
    let ovf_bits = splat(
        builder,
        i64::from(crate::state::Fpsr::OFC.bits() | crate::state::Fpsr::IXC.bits()),
    );
    let ufc_bits = splat(
        builder,
        i64::from(crate::state::Fpsr::UFC.bits() | crate::state::Fpsr::IXC.bits()),
    );
    let ixc_bits = splat(builder, i64::from(crate::state::Fpsr::IXC.bits()));

    let r0 = builder.ins().band(is_snan, ioc_bits);
    let r1 = builder.ins().band(is_ovf, ovf_bits);
    let r2 = builder.ins().band(is_sub_inexact, ufc_bits);
    let r3 = builder.ins().band(is_norm_inexact, ixc_bits);
    let lane_flags01 = builder.ins().bor(r0, r1);
    let lane_flags23 = builder.ins().bor(r2, r3);
    let lane_flags = builder.ins().bor(lane_flags01, lane_flags23);

    // Horizontal OR of all 4 lane exception masks into every 32-bit lane.
    let lf_b = vec_bitcast(builder, types::I8X16, lane_flags);
    let lf_hi = emit_i8x16_shuffle(
        builder,
        lf_b,
        lf_b,
        [8, 9, 10, 11, 12, 13, 14, 15, 0, 1, 2, 3, 4, 5, 6, 7],
    );
    let lf_or2 = builder.ins().bor(lf_b, lf_hi);
    let lf_hi2 = emit_i8x16_shuffle(
        builder,
        lf_or2,
        lf_or2,
        [4, 5, 6, 7, 0, 1, 2, 3, 12, 13, 14, 15, 8, 9, 10, 11],
    );
    let raised_all = builder.ins().bor(lf_or2, lf_hi2);

    // Pack the 4 u16 halves into bytes 0..8 and `raised` into bytes 8..12 (lane 2).
    let half_b = vec_bitcast(builder, types::I8X16, half_32);
    emit_i8x16_shuffle(
        builder,
        half_b,
        raised_all,
        [0, 1, 4, 5, 8, 9, 12, 13, 16, 17, 18, 19, 20, 21, 22, 23],
    )
}

/// Lower helper-backed crypto, CRC32C, carry-less multiply, and F16C intrinsics.
fn lower_helper_intrinsic(
    cfg: &crate::translation::ControlFlowGraph,
    builder: &mut FunctionBuilder,
    state: &mut CodeGenState,
    op: &crate::intermediate_repr::OperationData,
    dest_id: OperandId,
) -> bool {
    use Intrinsic as I;

    let result = match op.intrinsic {
        I::X86_AESENC => {
            let s = resolve_operand(cfg, builder, state, op.get_source(0));
            let k = resolve_operand(cfg, builder, state, op.get_source(1));
            call_v128_helper(
                builder,
                state,
                intrinsic_helpers::x86_aesenc as *const () as usize,
                &[s, k],
                None,
            )
        }
        I::X86_AESENCLAST => {
            let s = resolve_operand(cfg, builder, state, op.get_source(0));
            let k = resolve_operand(cfg, builder, state, op.get_source(1));
            call_v128_helper(
                builder,
                state,
                intrinsic_helpers::x86_aesenclast as *const () as usize,
                &[s, k],
                None,
            )
        }
        I::X86_AESDEC => {
            let s = resolve_operand(cfg, builder, state, op.get_source(0));
            let k = resolve_operand(cfg, builder, state, op.get_source(1));
            call_v128_helper(
                builder,
                state,
                intrinsic_helpers::x86_aesdec as *const () as usize,
                &[s, k],
                None,
            )
        }
        I::X86_AESDECLAST => {
            let s = resolve_operand(cfg, builder, state, op.get_source(0));
            let k = resolve_operand(cfg, builder, state, op.get_source(1));
            call_v128_helper(
                builder,
                state,
                intrinsic_helpers::x86_aesdeclast as *const () as usize,
                &[s, k],
                None,
            )
        }
        I::X86_AESIMC => {
            let s = resolve_operand(cfg, builder, state, op.get_source(0));
            call_v128_helper(
                builder,
                state,
                intrinsic_helpers::x86_aesimc as *const () as usize,
                &[s],
                None,
            )
        }
        I::X86_SHA256_MSG1 => {
            let d = resolve_operand(cfg, builder, state, op.get_source(0));
            let s = resolve_operand(cfg, builder, state, op.get_source(1));
            call_v128_helper(
                builder,
                state,
                intrinsic_helpers::x86_sha256_msg1 as *const () as usize,
                &[d, s],
                None,
            )
        }
        I::X86_SHA256_MSG2 => {
            let d = resolve_operand(cfg, builder, state, op.get_source(0));
            let s = resolve_operand(cfg, builder, state, op.get_source(1));
            call_v128_helper(
                builder,
                state,
                intrinsic_helpers::x86_sha256_msg2 as *const () as usize,
                &[d, s],
                None,
            )
        }
        I::X86_SHA256_RNDS2 => {
            let s1 = resolve_operand(cfg, builder, state, op.get_source(0));
            let s2 = resolve_operand(cfg, builder, state, op.get_source(1));
            let wk = resolve_operand(cfg, builder, state, op.get_source(2));
            call_v128_helper(
                builder,
                state,
                intrinsic_helpers::x86_sha256_rnds2 as *const () as usize,
                &[s1, s2, wk],
                None,
            )
        }
        I::X86_PCLMULQDQ => {
            let a = resolve_operand(cfg, builder, state, op.get_source(0));
            let b = resolve_operand(cfg, builder, state, op.get_source(1));
            let imm = intrinsic_imm(cfg, op.get_source(2));
            call_v128_helper(
                builder,
                state,
                intrinsic_helpers::x86_pclmulqdq as *const () as usize,
                &[a, b],
                Some(imm),
            )
        }
        I::X86_VCVTPH2PS => {
            let a = resolve_operand(cfg, builder, state, op.get_source(0));
            emit_half_to_single(builder, a)
        }
        I::X86_VCVTPS2PH => {
            let a = resolve_operand(cfg, builder, state, op.get_source(0));
            let imm = intrinsic_imm(cfg, op.get_source(1));
            if imm == 0 {
                emit_single_to_half_rne(builder, a)
            } else {
                call_v128_helper(
                    builder,
                    state,
                    intrinsic_helpers::x86_vcvtps2ph as *const () as usize,
                    &[a],
                    Some(imm),
                )
            }
        }
        I::X86_CRC32_8 | I::X86_CRC32_16 | I::X86_CRC32 => {
            let mut crc = resolve_operand(cfg, builder, state, op.get_source(0));
            let mut val = resolve_operand(cfg, builder, state, op.get_source(1));
            let wide = op.intrinsic == I::X86_CRC32 && cfg.operand(dest_id).ty == OperandType::I64;
            let (ty, fn_addr) = if wide {
                (
                    types::I64,
                    intrinsic_helpers::x86_crc32_64 as *const () as usize,
                )
            } else {
                let addr = match op.intrinsic {
                    I::X86_CRC32_8 => intrinsic_helpers::x86_crc32_8 as *const () as usize,
                    I::X86_CRC32_16 => intrinsic_helpers::x86_crc32_16 as *const () as usize,
                    _ => intrinsic_helpers::x86_crc32_32 as *const () as usize,
                };
                (types::I32, addr)
            };
            if builder.func.dfg.value_type(crc) != ty {
                crc = if ty == types::I64 {
                    builder.ins().uextend(types::I64, crc)
                } else {
                    builder.ins().ireduce(types::I32, crc)
                };
            }
            if builder.func.dfg.value_type(val) != ty {
                val = if ty == types::I64 {
                    builder.ins().uextend(types::I64, val)
                } else {
                    builder.ins().ireduce(types::I32, val)
                };
            }
            let mut sig = cranelift_codegen::ir::Signature::new(state.host_call_conv);
            sig.params.push(AbiParam::new(ty));
            sig.params.push(AbiParam::new(ty));
            sig.returns.push(AbiParam::new(ty));
            let sig_ref = builder.import_signature(sig);
            let callee = emit_host_fn_addr(builder, state, fn_addr as u64);
            let call = builder.ins().call_indirect(sig_ref, callee, &[crc, val]);
            builder.inst_results(call)[0]
        }
        _ => return false,
    };

    define_dest(cfg, builder, state, dest_id, result);
    true
}

/// Zero the upper 64 bits of an `I8X16` vector when `is_v128` is false (ARM64 V64 semantics).
fn mask_v64_if_needed(builder: &mut FunctionBuilder, v: Value, is_v128: bool) -> Value {
    if is_v128 {
        return v;
    }
    keep_lane0(builder, types::F64X2, v)
}

/// Lower ARM64 `AdvSIMD` / FP intrinsics emitted by the ARM64 helper paths.
fn lower_arm64_intrinsic(
    cfg: &crate::translation::ControlFlowGraph,
    builder: &mut FunctionBuilder,
    state: &mut CodeGenState,
    op: &crate::intermediate_repr::OperationData,
    dest_id: OperandId,
) -> bool {
    use Intrinsic as I;

    let base = I::from_raw(op.intrinsic.opcode());
    let is_v128 = (op.intrinsic.raw() & I::ARM64_V_TYPE_MASK) != 0;
    let size_bits = (op.intrinsic.raw() & I::ARM64_V_SIZE_MASK) >> I::ARM64_V_SIZE_SHIFT;

    let int_lane_ty = match size_bits {
        0 => types::I8X16,
        1 => types::I16X8,
        2 => types::I32X4,
        _ => types::I64X2,
    };
    let fp_lane_ty = if size_bits == 1 {
        types::F64X2
    } else {
        types::F32X4
    };

    let result = match base {
        // DUP (element) across vector.
        I::ARM64_DUP_VE => {
            let a = resolve_operand(cfg, builder, state, op.get_source(0));
            let idx = u8::try_from(intrinsic_imm(cfg, op.get_source(1))).expect("lane idx");
            let av = vec_bitcast(builder, int_lane_ty, a);
            let elem = builder.ins().extractlane(av, idx);
            let splat = builder.ins().splat(int_lane_ty, elem);
            let raw = vec_bitcast(builder, types::I8X16, splat);
            mask_v64_if_needed(builder, raw, is_v128)
        }
        // DUP (scalar element): extract lane `idx` into lane 0, zero upper lanes.
        I::ARM64_DUP_SE => {
            let a = resolve_operand(cfg, builder, state, op.get_source(0));
            let idx = u8::try_from(intrinsic_imm(cfg, op.get_source(1))).expect("lane idx");
            let av = vec_bitcast(builder, int_lane_ty, a);
            let elem = builder.ins().extractlane(av, idx);
            let zero_b = builder.ins().iconst(types::I8, 0);
            let zero_v = builder.ins().splat(types::I8X16, zero_b);
            let zero_typed = vec_bitcast(builder, int_lane_ty, zero_v);
            let inserted = builder.ins().insertlane(zero_typed, elem, 0);
            vec_bitcast(builder, types::I8X16, inserted)
        }
        // INS (element): dst[dst_idx] = src[src_idx].
        I::ARM64_INS_VE => {
            let dst = resolve_operand(cfg, builder, state, op.get_source(0));
            let dst_idx = u8::try_from(intrinsic_imm(cfg, op.get_source(1))).expect("dst lane");
            let src = resolve_operand(cfg, builder, state, op.get_source(2));
            let src_idx = u8::try_from(intrinsic_imm(cfg, op.get_source(3))).expect("src lane");
            let dv = vec_bitcast(builder, int_lane_ty, dst);
            let sv = vec_bitcast(builder, int_lane_ty, src);
            let elem = builder.ins().extractlane(sv, src_idx);
            let inserted = builder.ins().insertlane(dv, elem, dst_idx);
            vec_bitcast(builder, types::I8X16, inserted)
        }
        // Vector FP comparisons against register or zero.
        I::ARM64_FCMEQ_V
        | I::ARM64_FCMGE_V
        | I::ARM64_FCMGT_V
        | I::ARM64_FCMEQ_VZ
        | I::ARM64_FCMGE_VZ
        | I::ARM64_FCMGT_VZ
        | I::ARM64_FCMLE_VZ
        | I::ARM64_FCMLT_VZ => {
            let a = resolve_operand(cfg, builder, state, op.get_source(0));
            let av = vec_bitcast(builder, fp_lane_ty, a);
            let bv = if matches!(base, I::ARM64_FCMEQ_V | I::ARM64_FCMGE_V | I::ARM64_FCMGT_V) {
                let b = resolve_operand(cfg, builder, state, op.get_source(1));
                vec_bitcast(builder, fp_lane_ty, b)
            } else if fp_lane_ty == types::F64X2 {
                let z = builder.ins().f64const(0.0);
                builder.ins().splat(types::F64X2, z)
            } else {
                let z = builder.ins().f32const(0.0);
                builder.ins().splat(types::F32X4, z)
            };
            let cc = match base {
                I::ARM64_FCMEQ_V | I::ARM64_FCMEQ_VZ => FloatCC::Equal,
                I::ARM64_FCMGE_V | I::ARM64_FCMGE_VZ => FloatCC::GreaterThanOrEqual,
                I::ARM64_FCMGT_V | I::ARM64_FCMGT_VZ => FloatCC::GreaterThan,
                I::ARM64_FCMLE_VZ => FloatCC::LessThanOrEqual,
                _ => FloatCC::LessThan,
            };
            let mask = builder.ins().fcmp(cc, av, bv);
            let raw = vec_bitcast(builder, types::I8X16, mask);
            mask_v64_if_needed(builder, raw, is_v128)
        }
        // Scalar FP compare returning NZCV in bits 31..28.
        I::ARM64_FCMP_S | I::ARM64_FCMPE_S => {
            let a = resolve_operand(cfg, builder, state, op.get_source(0));
            let av = vec_bitcast(builder, fp_lane_ty, a);
            let a0 = builder.ins().extractlane(av, 0);
            let b0 = if cfg.operand(op.get_source(1)).ty == OperandType::V128 {
                let b = resolve_operand(cfg, builder, state, op.get_source(1));
                let bv = vec_bitcast(builder, fp_lane_ty, b);
                builder.ins().extractlane(bv, 0)
            } else if fp_lane_ty == types::F64X2 {
                builder.ins().f64const(0.0)
            } else {
                builder.ins().f32const(0.0)
            };
            let is_lt = builder.ins().fcmp(FloatCC::LessThan, a0, b0);
            let is_eq = builder.ins().fcmp(FloatCC::Equal, a0, b0);
            let is_ge_or_un = builder
                .ins()
                .fcmp(FloatCC::UnorderedOrGreaterThanOrEqual, a0, b0);
            let is_un = builder.ins().fcmp(FloatCC::Unordered, a0, b0);

            let n_bit = builder.ins().uextend(types::I32, is_lt);
            let n_sh = builder.ins().ishl_imm(n_bit, 31);
            let z_bit = builder.ins().uextend(types::I32, is_eq);
            let z_sh = builder.ins().ishl_imm(z_bit, 30);
            let c_bit = builder.ins().uextend(types::I32, is_ge_or_un);
            let c_sh = builder.ins().ishl_imm(c_bit, 29);
            let v_bit = builder.ins().uextend(types::I32, is_un);
            let v_sh = builder.ins().ishl_imm(v_bit, 28);

            let nz = builder.ins().bor(n_sh, z_sh);
            let cv = builder.ins().bor(c_sh, v_sh);
            builder.ins().bor(nz, cv)
        }
        _ => return false,
    };

    define_dest(cfg, builder, state, dest_id, result);
    true
}

/// The direction/signedness of a packed shift-by-scalar-count.
#[derive(Clone, Copy)]
enum PackedShiftKind {
    /// `PSLL*` -- logical left.
    Left,
    /// `PSRL*` -- logical right.
    LogicalRight,
    /// `PSRA*` -- arithmetic (sign-extending) right.
    ArithRight,
}

/// Lower a packed shift-by-scalar-count intrinsic (`PSLL*`/`PSRL*`/`PSRA*`) over
/// the lane width `lane_ty`, reproducing x86 semantics exactly: once the scalar
/// count reaches the lane width the logical shifts yield all-zero lanes and the
/// arithmetic shift yields a full sign fill -- whereas Cranelift's shift masks
/// the count modulo the lane width, so the out-of-range case is handled here.
/// Returns the result in the guest `I8X16` register form.
fn lower_packed_shift(
    cfg: &crate::translation::ControlFlowGraph,
    builder: &mut FunctionBuilder,
    state: &mut CodeGenState,
    op: &crate::intermediate_repr::OperationData,
    lane_ty: cranelift_codegen::ir::Type,
    kind: PackedShiftKind,
) -> Value {
    let a = resolve_operand(cfg, builder, state, op.get_source(0));
    // The shift count is always a compile-time constant operand (every NEON shift
    // emitter passes `const_i32(shift)`), so read it as an immediate -- mirroring
    // `byte_shift` (`PSRLDQ`) -- rather than materializing a value.
    let count = intrinsic_imm(cfg, op.get_source(1));
    let av = vec_bitcast(builder, lane_ty, a);
    let width = u64::from(lane_ty.lane_type().bits());
    let const_amt = |builder: &mut FunctionBuilder, n: u64| {
        builder
            .ins()
            .iconst(types::I32, i64::try_from(n).expect("shift amount fits i64"))
    };
    let r = match kind {
        PackedShiftKind::ArithRight => {
            // x86 PSRA saturates the count at width-1 (a full sign fill); an
            // arithmetic shift by width-1 already produces all sign bits.
            let amt = const_amt(builder, count.min(width - 1));
            builder.ins().sshr(av, amt)
        }
        // x86 logical shift by >= the lane width yields all-zero lanes (Cranelift
        // would instead mask the count modulo the width).
        PackedShiftKind::Left | PackedShiftKind::LogicalRight if count >= width => {
            let z = builder.ins().iconst(lane_ty.lane_type(), 0);
            builder.ins().splat(lane_ty, z)
        }
        PackedShiftKind::Left => {
            let amt = const_amt(builder, count);
            builder.ins().ishl(av, amt)
        }
        PackedShiftKind::LogicalRight => {
            let amt = const_amt(builder, count);
            builder.ins().ushr(av, amt)
        }
    };
    vec_bitcast(builder, types::I8X16, r)
}

/// Interleave `count` lanes of the two operands at `lane_ty`, starting at lane
/// `base`: `r[2i] = a[base+i]`, `r[2i+1] = b[base+i]`. Lowered to a single
/// native Cranelift `shuffle` (`punpckl*`/`punpckh*`).
fn unpack(
    builder: &mut FunctionBuilder,
    state: &mut CodeGenState,
    cfg: &crate::translation::ControlFlowGraph,
    op: &crate::intermediate_repr::OperationData,
    lane_ty: cranelift_codegen::ir::Type,
    count: u8,
    base: u8,
) -> Value {
    let a_raw = resolve_operand(cfg, builder, state, op.get_source(0));
    let b_raw = resolve_operand(cfg, builder, state, op.get_source(1));
    let a8 = vec_bitcast(builder, types::I8X16, a_raw);
    let b8 = vec_bitcast(builder, types::I8X16, b_raw);
    let lane_bytes = lane_ty.lane_type().bytes() as usize;
    let mut mask = [0u8; 16];
    for i in 0..usize::from(count) {
        let src_lane = usize::from(base) + i;
        let a_byte = src_lane * lane_bytes;
        let b_byte = 16 + a_byte;
        let dst_a = (2 * i) * lane_bytes;
        let dst_b = (2 * i + 1) * lane_bytes;
        for j in 0..lane_bytes {
            mask[dst_a + j] = (a_byte + j) as u8;
            mask[dst_b + j] = (b_byte + j) as u8;
        }
    }
    emit_i8x16_shuffle(builder, a8, b8, mask)
}

/// Shift the whole 128-bit register by `imm` bytes, zero filling (x86
/// `PSRLDQ`/`PSLLDQ`) using a single native Cranelift `shuffle`.
fn byte_shift(
    cfg: &crate::translation::ControlFlowGraph,
    builder: &mut FunctionBuilder,
    state: &mut CodeGenState,
    op: &crate::intermediate_repr::OperationData,
    right: bool,
) -> Value {
    let a_raw = resolve_operand(cfg, builder, state, op.get_source(0));
    let a8 = vec_bitcast(builder, types::I8X16, a_raw);
    let count = (intrinsic_imm(cfg, op.get_source(1)) & 0xff) as usize;
    if count == 0 {
        return a8;
    }
    let zero = emit_zero_i8x16(builder);
    if count >= 16 {
        return zero;
    }
    let mut mask = [16u8; 16];
    for (i, slot) in mask.iter_mut().enumerate() {
        let src = if right {
            let s = i + count;
            (s < 16).then_some(s)
        } else {
            i.checked_sub(count)
        };
        if let Some(s) = src {
            *slot = s as u8;
        }
    }
    emit_i8x16_shuffle(builder, a8, zero, mask)
}

/// Classify the lane shape of a scalar/packed FP intrinsic as
/// `(float vector type, is-scalar)`. Single precision (`.PS`/`.SS`) maps to
/// `F32X4`, double (`.PD`/`.SD`) to `F64X2`; the `.SS`/`.SD` scalar forms operate
/// on lane 0 only.
const fn fp_intrinsic_shape(intrinsic: Intrinsic) -> Option<(cranelift_codegen::ir::Type, bool)> {
    use Intrinsic as I;
    let shape = match intrinsic {
        I::X86_ADDPS
        | I::X86_SUBPS
        | I::X86_MULPS
        | I::X86_DIVPS
        | I::X86_MINPS
        | I::X86_MAXPS
        | I::X86_SQRTPS
        | I::X86_CMPPS => (types::F32X4, false),
        I::X86_ADDSS
        | I::X86_SUBSS
        | I::X86_MULSS
        | I::X86_DIVSS
        | I::X86_MINSS
        | I::X86_MAXSS
        | I::X86_SQRTSS
        | I::X86_CMPSS => (types::F32X4, true),
        I::X86_ADDPD
        | I::X86_SUBPD
        | I::X86_MULPD
        | I::X86_DIVPD
        | I::X86_MINPD
        | I::X86_MAXPD
        | I::X86_SQRTPD
        | I::X86_CMPPD => (types::F64X2, false),
        I::X86_ADDSD
        | I::X86_SUBSD
        | I::X86_MULSD
        | I::X86_DIVSD
        | I::X86_MINSD
        | I::X86_MAXSD
        | I::X86_SQRTSD
        | I::X86_CMPSD => (types::F64X2, true),
        _ => return None,
    };
    Some(shape)
}

/// Lower the scalar/packed x86 floating-point intrinsics with native Cranelift
/// FP ops. The NEON FP emitters are written against these x86 intrinsic
/// semantics (the AArch64-specific NaN handling is composed *around* them by
/// the emitters), so each intrinsic reproduces its x86 instruction exactly.
/// Returns `true` when `op.intrinsic` was handled.
fn lower_fp_intrinsic(
    cfg: &crate::translation::ControlFlowGraph,
    builder: &mut FunctionBuilder,
    state: &mut CodeGenState,
    op: &crate::intermediate_repr::OperationData,
    dest_id: OperandId,
) -> bool {
    use Intrinsic as I;

    // FP logical ops act on the whole 128-bit register, like the integer bitops.
    match op.intrinsic {
        I::X86_ANDPS
        | I::X86_ANDPD
        | I::X86_ANDNPS
        | I::X86_ANDNPD
        | I::X86_XORPS
        | I::X86_XORPD => {
            let a = resolve_operand(cfg, builder, state, op.get_source(0));
            let b = resolve_operand(cfg, builder, state, op.get_source(1));
            let res = match op.intrinsic {
                I::X86_ANDPS | I::X86_ANDPD => builder.ins().band(a, b),
                I::X86_XORPS | I::X86_XORPD => builder.ins().bxor(a, b),
                // ANDN(a, b) = (~a) & b == `band_not(b, a)`.
                _ => builder.ins().band_not(b, a),
            };
            define_dest(cfg, builder, state, dest_id, res);
            return true;
        }
        I::X86_BLENDVPS => {
            lower_fp_blendv(cfg, builder, state, op, dest_id, types::I32X4, 31);
            return true;
        }
        I::X86_BLENDVPD => {
            lower_fp_blendv(cfg, builder, state, op, dest_id, types::I64X2, 63);
            return true;
        }
        // CVTSS2SD: low f32 of source 1 -> f64 in lane 0; upper 64 bits taken
        // from source 0 (the destination), exactly like the x86 instruction.
        I::X86_CVTSS2SD => {
            let base = resolve_operand(cfg, builder, state, op.get_source(0));
            let src = resolve_operand(cfg, builder, state, op.get_source(1));
            let srcf = vec_bitcast(builder, types::F32X4, src);
            let lane = builder.ins().extractlane(srcf, 0);
            let promoted = builder.ins().fpromote(types::F64, lane);
            let basef = vec_bitcast(builder, types::F64X2, base);
            let res = builder.ins().insertlane(basef, promoted, 0);
            let res = vec_bitcast(builder, types::I8X16, res);
            define_dest(cfg, builder, state, dest_id, res);
            return true;
        }
        // CVTSD2SS: low f64 of source 1 -> f32 in lane 0; upper 96 bits taken
        // from source 0 (the destination), exactly like the x86 instruction.
        I::X86_CVTSD2SS => {
            let base = resolve_operand(cfg, builder, state, op.get_source(0));
            let src = resolve_operand(cfg, builder, state, op.get_source(1));
            let srcf = vec_bitcast(builder, types::F64X2, src);
            let lane = builder.ins().extractlane(srcf, 0);
            let demoted = builder.ins().fdemote(types::F32, lane);
            let basef = vec_bitcast(builder, types::F32X4, base);
            let res = builder.ins().insertlane(basef, demoted, 0);
            let res = vec_bitcast(builder, types::I8X16, res);
            define_dest(cfg, builder, state, dest_id, res);
            return true;
        }
        _ => {}
    }

    // Fused multiply-add / negated multiply-add (`a + n * m` / `a - n * m`).
    let fused = match op.intrinsic {
        I::X86_VFMADD231PS => Some((types::F32X4, false, false)),
        I::X86_VFMADD231SS => Some((types::F32X4, true, false)),
        I::X86_VFMADD231PD => Some((types::F64X2, false, false)),
        I::X86_VFMADD231SD => Some((types::F64X2, true, false)),
        I::X86_VFNMADD231PS => Some((types::F32X4, false, true)),
        I::X86_VFNMADD231SS => Some((types::F32X4, true, true)),
        I::X86_VFNMADD231PD => Some((types::F64X2, false, true)),
        I::X86_VFNMADD231SD => Some((types::F64X2, true, true)),
        _ => None,
    };
    if let Some((fty, scalar, negate)) = fused {
        lower_fp_fused(cfg, builder, state, op, dest_id, fty, scalar, negate);
        return true;
    }

    let Some((fty, scalar)) = fp_intrinsic_shape(op.intrinsic) else {
        return false;
    };
    match op.intrinsic {
        I::X86_SQRTPS | I::X86_SQRTSS | I::X86_SQRTPD | I::X86_SQRTSD => {
            lower_fp_sqrt(cfg, builder, state, op, dest_id, fty, scalar);
        }
        I::X86_CMPPS | I::X86_CMPSS | I::X86_CMPPD | I::X86_CMPSD => {
            lower_fp_compare(cfg, builder, state, op, dest_id, fty, scalar);
        }
        _ => lower_fp_binary(cfg, builder, state, op, dest_id, fty, scalar),
    }
    true
}

/// Resolve operand `index` of an FP intrinsic as the value to compute on: lane 0
/// as a scalar for the `.SS`/`.SD` forms, otherwise the whole `fty` vector.
fn fp_source(
    cfg: &crate::translation::ControlFlowGraph,
    builder: &mut FunctionBuilder,
    state: &mut CodeGenState,
    op: &crate::intermediate_repr::OperationData,
    index: usize,
    fty: cranelift_codegen::ir::Type,
    scalar: bool,
) -> Value {
    let v = resolve_operand(cfg, builder, state, op.get_source(index));
    if scalar {
        extract_float_lane0(builder, fty, v)
    } else {
        vec_bitcast(builder, fty, v)
    }
}

/// Define an FP intrinsic's destination from the value computed on
/// [`fp_source`] operands. A scalar result replaces lane 0 of source 0, whose
/// upper lanes the x86 `.SS`/`.SD` forms preserve.
fn define_fp_result(
    cfg: &crate::translation::ControlFlowGraph,
    builder: &mut FunctionBuilder,
    state: &mut CodeGenState,
    op: &crate::intermediate_repr::OperationData,
    dest_id: OperandId,
    fty: cranelift_codegen::ir::Type,
    scalar: bool,
    value: Value,
) {
    let res = if scalar {
        let base = resolve_operand(cfg, builder, state, op.get_source(0));
        let base = vec_bitcast(builder, fty, base);
        builder.ins().insertlane(base, value, 0)
    } else {
        value
    };
    let res = vec_bitcast(builder, types::I8X16, res);
    define_dest(cfg, builder, state, dest_id, res);
}

/// Lower a fused multiply-add: sources `[a, n, m]`, result `a + n * m`, or
/// `a - n * m` when `negate` is set.
///
/// `AArch64` rounds these once. Hosts without a native FMA fall back to a
/// separately rounded multiply and add.
fn lower_fp_fused(
    cfg: &crate::translation::ControlFlowGraph,
    builder: &mut FunctionBuilder,
    state: &mut CodeGenState,
    op: &crate::intermediate_repr::OperationData,
    dest_id: OperandId,
    fty: cranelift_codegen::ir::Type,
    scalar: bool,
    negate: bool,
) {
    let a = fp_source(cfg, builder, state, op, 0, fty, scalar);
    let n = fp_source(cfg, builder, state, op, 1, fty, scalar);
    let m = fp_source(cfg, builder, state, op, 2, fty, scalar);
    let value = if state.has_native_fma {
        let n = if negate { builder.ins().fneg(n) } else { n };
        builder.ins().fma(n, m, a)
    } else {
        let product = builder.ins().fmul(n, m);
        if negate {
            builder.ins().fsub(a, product)
        } else {
            builder.ins().fadd(a, product)
        }
    };
    define_fp_result(cfg, builder, state, op, dest_id, fty, scalar, value);
}

/// Replace lane 0 of `base` with lane 0 of `full` (the upper lanes of a scalar
/// `.SS`/`.SD` result are preserved from the first operand, per x86).
fn fp_scalar_splice(builder: &mut FunctionBuilder, base: Value, full: Value) -> Value {
    let lane0 = builder.ins().extractlane(full, 0);
    builder.ins().insertlane(base, lane0, 0)
}

/// Lower an FP binary intrinsic (add/sub/mul/div/min/max). The scalar forms
/// compute on lane 0 alone, so the unused lanes never cost a slow divide.
fn lower_fp_binary(
    cfg: &crate::translation::ControlFlowGraph,
    builder: &mut FunctionBuilder,
    state: &mut CodeGenState,
    op: &crate::intermediate_repr::OperationData,
    dest_id: OperandId,
    fty: cranelift_codegen::ir::Type,
    scalar: bool,
) {
    use Intrinsic as I;
    let a = fp_source(cfg, builder, state, op, 0, fty, scalar);
    let b = fp_source(cfg, builder, state, op, 1, fty, scalar);
    let value = match op.intrinsic {
        I::X86_ADDPS | I::X86_ADDSS | I::X86_ADDPD | I::X86_ADDSD => builder.ins().fadd(a, b),
        I::X86_SUBPS | I::X86_SUBSS | I::X86_SUBPD | I::X86_SUBSD => builder.ins().fsub(a, b),
        I::X86_MULPS | I::X86_MULSS | I::X86_MULPD | I::X86_MULSD => builder.ins().fmul(a, b),
        I::X86_DIVPS | I::X86_DIVSS | I::X86_DIVPD | I::X86_DIVSD => builder.ins().fdiv(a, b),
        I::X86_MAXPS | I::X86_MAXSS | I::X86_MAXPD | I::X86_MAXSD => {
            fp_x86_minmax(builder, a, b, true)
        }
        // MIN.
        _ => fp_x86_minmax(builder, a, b, false),
    };
    define_fp_result(cfg, builder, state, op, dest_id, fty, scalar, value);
}

/// x86 `MINPS`/`MAXPS` semantics: `lane = (a OP b) ? a : b` with an *ordered*
/// strict comparison -- so a NaN operand or an exact tie yields `b` (the second
/// source), unlike IEEE `fmin`/`fmax`. The NEON emitters rely on this exact
/// behaviour for their sign-of-zero / NaN fix-ups.
///
/// Both directions compare with `LessThan` (`a > b` is `b < a`) because that is
/// the shape Cranelift matches to a single `MIN*`/`MAX*` instruction.
fn fp_x86_minmax(builder: &mut FunctionBuilder, a: Value, b: Value, is_max: bool) -> Value {
    let (lhs, rhs) = if is_max { (b, a) } else { (a, b) };
    let mask = builder.ins().fcmp(FloatCC::LessThan, lhs, rhs);
    let ty = builder.func.dfg.value_type(a);
    if ty.is_vector() {
        let mask = vec_bitcast(builder, ty, mask);
        // bitselect(mask, a, b) = mask ? a : b.
        builder.ins().bitselect(mask, a, b)
    } else {
        builder.ins().select(mask, a, b)
    }
}

/// Lower an FP square-root intrinsic.
fn lower_fp_sqrt(
    cfg: &crate::translation::ControlFlowGraph,
    builder: &mut FunctionBuilder,
    state: &mut CodeGenState,
    op: &crate::intermediate_repr::OperationData,
    dest_id: OperandId,
    fty: cranelift_codegen::ir::Type,
    scalar: bool,
) {
    let a = fp_source(cfg, builder, state, op, 0, fty, scalar);
    let value = builder.ins().sqrt(a);
    define_fp_result(cfg, builder, state, op, dest_id, fty, scalar, value);
}

/// Lower an FP compare intrinsic (`CMPPS`/`CMPSS`/`CMPPD`/`CMPSD`). Source 2 is
/// the predicate immediate (the x86 `CMP` 5-bit encoding); the result is a
/// per-lane all-ones / all-zeros mask.
fn lower_fp_compare(
    cfg: &crate::translation::ControlFlowGraph,
    builder: &mut FunctionBuilder,
    state: &mut CodeGenState,
    op: &crate::intermediate_repr::OperationData,
    dest_id: OperandId,
    fty: cranelift_codegen::ir::Type,
    scalar: bool,
) {
    let a = resolve_operand(cfg, builder, state, op.get_source(0));
    let b = resolve_operand(cfg, builder, state, op.get_source(1));
    let pred = cfg.operand(op.get_source(2)).value;
    let cc = fp_cmp_condition(pred);
    let av = vec_bitcast(builder, fty, a);
    let bv = vec_bitcast(builder, fty, b);
    let mask = builder.ins().fcmp(cc, av, bv);
    let res = if scalar {
        // Scalar compare: lane 0 holds the mask, upper lanes keep `a`'s bits.
        // The mask is copied as a float lane to stay in the vector registers.
        let mask = vec_bitcast(builder, fty, mask);
        fp_scalar_splice(builder, av, mask)
    } else {
        mask
    };
    let res = vec_bitcast(builder, types::I8X16, res);
    define_dest(cfg, builder, state, dest_id, res);
}

/// Map an x86 `CMP` predicate immediate (the `CmpCondition` values the NEON FP
/// emitters pass) to a Cranelift `FloatCC`.
const fn fp_cmp_condition(pred: u64) -> FloatCC {
    match pred {
        1 => FloatCC::LessThan,
        2 => FloatCC::LessThanOrEqual,
        3 => FloatCC::Unordered,
        5 => FloatCC::UnorderedOrGreaterThanOrEqual,
        6 => FloatCC::UnorderedOrGreaterThan,
        7 | 23 => FloatCC::Ordered,
        13 => FloatCC::GreaterThanOrEqual,
        14 => FloatCC::GreaterThan,
        // 0 (EQ_OQ) and any unmodelled predicate.
        _ => FloatCC::Equal,
    }
}

/// Lower a `BLENDVPS`/`BLENDVPD` select: per lane, take source 1 when the mask
/// lane's sign bit is set, else source 0. The sign bit is broadcast across the
/// lane (an arithmetic shift) so any mask -- not just all-ones -- behaves like
/// the hardware's sign-bit test.
fn lower_fp_blendv(
    cfg: &crate::translation::ControlFlowGraph,
    builder: &mut FunctionBuilder,
    state: &mut CodeGenState,
    op: &crate::intermediate_repr::OperationData,
    dest_id: OperandId,
    ity: cranelift_codegen::ir::Type,
    sign_shift: i64,
) {
    let a = resolve_operand(cfg, builder, state, op.get_source(0));
    let b = resolve_operand(cfg, builder, state, op.get_source(1));
    let mask = resolve_operand(cfg, builder, state, op.get_source(2));
    let ai = vec_bitcast(builder, ity, a);
    let bi = vec_bitcast(builder, ity, b);
    let mi = vec_bitcast(builder, ity, mask);
    let smear = builder.ins().sshr_imm(mi, sign_shift);
    // bitselect(smear, b, a) = sign-bit ? b : a.
    let sel = builder.ins().bitselect(smear, bi, ai);
    let res = vec_bitcast(builder, types::I8X16, sel);
    define_dest(cfg, builder, state, dest_id, res);
}

/// Mark the block being filled as rarely executed.
fn mark_current_block_cold(builder: &mut FunctionBuilder) {
    if let Some(block) = builder.current_block() {
        builder.set_cold_block(block);
    }
}

/// Round a floating-point value to an integral value (keeping its FP type) per
/// an `fp_rounding_mode` selector.
///
/// With `has_round` every mode but `TO_NEAREST_AWAY`, which x86 lacks, is a single
/// `ROUNDSS`/`ROUNDSD` on x86-64. The immediate gives the rounding mode, so the
/// result does not depend on the host MXCSR one, and like `FRINT*` it keeps the sign
/// of zero (also where a fraction rounds to zero), passes infinities through, and
/// quiets a NaN.
///
/// The remaining cases are built from `trunc`, compares, and arithmetic. Without
/// `has_round`, `ceil`/`floor`/`nearest` would lower to libcalls, which this JIT does
/// not link (it discards relocations), so they would call an unrelocated address.
fn lower_fp_round(builder: &mut FunctionBuilder, a: Value, mode: u64, has_round: bool) -> Value {
    use cranelift_codegen::ir::condcodes::FloatCC;

    // These need no rounding constants. Returning early avoids materializing dead
    // `f32const`/`f64const` values (each lowers to a constant-pool entry), which
    // keeps the common `FCVTZ*` path constant-free.
    match mode {
        0 if has_round => return builder.ins().nearest(a),
        1 if has_round => return builder.ins().ceil(a),
        2 if has_round => return builder.ins().floor(a),
        3 => return builder.ins().trunc(a),
        _ => {}
    }

    let ty = builder.func.dfg.value_type(a);
    let one = if ty == types::F32 {
        builder.ins().f32const(1.0f32)
    } else {
        builder.ins().f64const(1.0f64)
    };
    let half = if ty == types::F32 {
        builder.ins().f32const(0.5f32)
    } else {
        builder.ins().f64const(0.5f64)
    };

    match mode {
        // TOWARDS_PLUS_INFINITY (ceil): trunc, +1 when a positive fraction was dropped.
        1 => {
            let t = builder.ins().trunc(a);
            let gt = builder.ins().fcmp(FloatCC::GreaterThan, a, t);
            let tp = builder.ins().fadd(t, one);
            builder.ins().select(gt, tp, t)
        }
        // TOWARDS_MINUS_INFINITY (floor): trunc, -1 when a negative fraction was dropped.
        2 => {
            let t = builder.ins().trunc(a);
            let lt = builder.ins().fcmp(FloatCC::LessThan, a, t);
            let tm = builder.ins().fsub(t, one);
            builder.ins().select(lt, tm, t)
        }
        // TO_NEAREST_AWAY (ties away from zero): compare exact fractional part
        // `fabs(a - trunc(a)) >= 0.5`. Exact for `0.5 - 1 ULP`, exact on odd
        // integers in `[2^23, 2^24)` / `[2^52, 2^53)`, and invariant to host
        // MXCSR rounding mode (`RN`/`RTZ`/`RM`/`RP`).
        4 => {
            let t = builder.ins().trunc(a);
            let diff = builder.ins().fsub(a, t);
            let frac = builder.ins().fabs(diff);
            let ge_half = builder.ins().fcmp(FloatCC::GreaterThanOrEqual, frac, half);
            let step = builder.ins().fcopysign(one, a);
            let away = builder.ins().fadd(t, step);
            builder.ins().select(ge_half, away, t)
        }
        // TO_NEAREST (ties to even): round away from zero iff `frac > 0.5` or
        // (`frac == 0.5 && trunc(a)` is odd). Exact on boundary values, odd
        // large integers, NaN/Inf, and invariant to host MXCSR rounding mode.
        _ => {
            let t = builder.ins().trunc(a);
            let diff = builder.ins().fsub(a, t);
            let frac = builder.ins().fabs(diff);
            let gt_half = builder.ins().fcmp(FloatCC::GreaterThan, frac, half);
            let eq_half = builder.ins().fcmp(FloatCC::Equal, frac, half);
            // `t` is odd iff `t * 0.5 != trunc(t * 0.5)` (`* 0.5` is exact).
            let half_t = builder.ins().fmul(t, half);
            let trunc_half_t = builder.ins().trunc(half_t);
            let t_odd = builder.ins().fcmp(FloatCC::NotEqual, half_t, trunc_half_t);
            let tie_odd = builder.ins().band(eq_half, t_odd);
            let round_away = builder.ins().bor(gt_half, tie_odd);
            let step = builder.ins().fcopysign(one, a);
            let away = builder.ins().fadd(t, step);
            builder.ins().select(round_away, away, t)
        }
    }
}

/// Lower a Compare instruction.
///
/// Sources: `[op1, op2, comparison_const]`
fn lower_compare(
    cfg: &crate::translation::ControlFlowGraph,
    builder: &mut FunctionBuilder,
    state: &mut CodeGenState,
    op: &crate::intermediate_repr::OperationData,
    dest_id: OperandId,
) -> Result<(), CodeGenError> {
    let s0 = op.get_source(0);
    let s1 = op.get_source(1);
    let s2 = op.get_source(2); // comparison kind constant

    let a = resolve_operand(cfg, builder, state, s0);
    let b = resolve_operand(cfg, builder, state, s1);

    let cmp_val = cfg.operand(s2);
    #[allow(clippy::cast_possible_truncation)]
    let comparison = comparison_from_i32(cmp_val.value as i32);

    let src_ty = cfg.operand(s0).ty;
    let is_float = src_ty == OperandType::FP32 || src_ty == OperandType::FP64;

    let cmp = if is_float {
        let cc = to_float_cc(comparison);
        builder.ins().fcmp(cc, a, b)
    } else {
        let cc = to_int_cc(comparison);
        builder.ins().icmp(cc, a, b)
    };

    // Cranelift `icmp`/`fcmp` yield an `I8` boolean, but the IR models a
    // comparison result as `I32` (see `EmitterContext::i_compare`). Widen it so
    // the materialized value matches the destination variable's declared type
    // (e.g. when a comparison feeds a register write rather than a branch).
    let result = builder.ins().uextend(types::I32, cmp);

    define_dest(cfg, builder, state, dest_id, result);
    Ok(())
}

/// Lower a `BranchIf` instruction.
///
/// Sources: `[op1, op2, comparison_const]`
/// Block successor 0 = fall-through (false), successor 1 = branch target (true).
fn lower_branch_if(
    cfg: &crate::translation::ControlFlowGraph,
    builder: &mut FunctionBuilder,
    state: &mut CodeGenState,
    op: &crate::intermediate_repr::OperationData,
    block_id: BasicBlockId,
) -> Result<(), CodeGenError> {
    let s0 = op.get_source(0);
    let s1 = op.get_source(1);
    let s2 = op.get_source(2); // comparison kind constant

    let a = resolve_operand(cfg, builder, state, s0);
    let b = resolve_operand(cfg, builder, state, s1);

    let cmp_val = cfg.operand(s2);
    #[allow(clippy::cast_possible_truncation)]
    let comparison = comparison_from_i32(cmp_val.value as i32);

    let src_ty = cfg.operand(s0).ty;
    let is_float = src_ty == OperandType::FP32 || src_ty == OperandType::FP64;

    // Produce a boolean condition.
    let cond = if is_float {
        let cc = to_float_cc(comparison);
        builder.ins().fcmp(cc, a, b)
    } else {
        let cc = to_int_cc(comparison);
        builder.ins().icmp(cc, a, b)
    };

    let block = cfg.block(block_id);

    // successor[0] = false/fall-through, successor[1] = true/branch target
    if block.successors_count() >= 2 {
        let false_target = block.get_successor(0);
        let true_target = block.get_successor(1);

        let cl_true_block = state
            .get_block(true_target.index())
            .expect("true target block");
        let cl_false_block = state
            .get_block(false_target.index())
            .expect("false target block");

        builder
            .ins()
            .brif(cond, cl_true_block, &[], cl_false_block, &[]);
    } else if block.successors_count() == 1 {
        // Degenerate case: conditional branch with only one successor.
        let target = block.get_successor(0);
        let cl_target = state
            .get_block(target.index())
            .expect("branch target block");
        builder.ins().brif(cond, cl_target, &[], cl_target, &[]);
    }

    Ok(())
}

/// How a call interacts with the promoted guest registers held in host registers.
#[derive(Clone, Copy, PartialEq, Eq)]
enum CallEffect {
    /// Never touches guest registers: they stay live across the call.
    None,
    /// May read guest Integer and Vector registers (`0..64`) from `NativeContext`,
    /// never Flag/`FpFlag` slots (`64..128`), and never writes any back: flush only
    /// dirty Int/Vec slots before the call, no reload after it.
    ReadsIntVecContext,
    /// May read and write guest registers (or must act as a barrier for FP
    /// arithmetic): flush before the call and reload after it.
    ReadsWritesContext,
}

/// Classify the call operation `op` (sources `[address, args...]`). A tail call
/// always syncs, being the function's last chance to write registers back.
fn call_effect(
    cfg: &crate::translation::ControlFlowGraph,
    op: &crate::intermediate_repr::OperationData,
) -> CallEffect {
    let addr_op = cfg.operand(op.get_source(0));
    if op.instruction == Instruction::Call && addr_op.kind == OperandKind::Constant {
        host_call_effect(addr_op.value)
    } else {
        CallEffect::ReadsWritesContext
    }
}

/// Classify a constant `extern "C"` host helper target. Unlisted helpers get the
/// full flush + reload.
///
/// `check_synchronization` is `ReadsIntVecContext`: its handler parks the thread
/// and snapshots guest Integer/Vector registers (`0..64`) for GC / preemption,
/// never modifying them (and never reading flags). Neither this call nor the
/// return that follows once the context has stopped (see [`register_sync`]) writes
/// `N/Z/C/V` back, which lets Cranelift eliminate their dead math in fused
/// `CMP; B.cond` loops.
///
/// NOTE: `arm_fp_mode::{host_set_arm_fp_mode, host_reset_arm_fp_mode,
/// host_set_mxcsr}` MUST stay `ReadsWritesContext`: Cranelift treats `fadd`/
/// `fsub`/`fmul`/`fdiv`/`sqrt` as pure ops with no control/MXCSR dependency, so
/// omitting the register flush/reload barrier around those MXCSR transitions
/// lets Cranelift's e-graph hoist or sink FP arithmetic outside the guest
/// rounding mode bracket. `host_enter_arm_fp_mode` alone needs no barrier; the
/// `arm_fp_mode` module docs explain why.
fn host_call_effect(fn_addr: u64) -> CallEffect {
    use crate::instructions::native_interface;
    if fn_addr as usize == native_interface::check_synchronization as *const () as usize {
        CallEffect::ReadsIntVecContext
    } else if is_pure_host_call(fn_addr) {
        CallEffect::None
    } else {
        CallEffect::ReadsWritesContext
    }
}

/// Whether a host helper is only ever called from a rarely-taken block: the
/// exhausted synchronization budget, or a guest FP mode other than the default.
fn is_cold_host_call(fn_addr: u64) -> bool {
    use crate::instructions::native_interface;
    use crate::instructions::soft_float::jit as soft_float;
    let addr = fn_addr as usize;
    #[cfg(target_arch = "x86_64")]
    {
        use crate::instructions::arm_fp_mode;
        if addr == arm_fp_mode::host_enter_arm_fp_mode as *const () as usize
            || addr == arm_fp_mode::host_reset_arm_fp_mode as *const () as usize
        {
            return true;
        }
    }
    addr == native_interface::check_synchronization as *const () as usize
        || addr == soft_float::fcvtl_f16x4_to_f32x4 as *const () as usize
        || addr == soft_float::fcvtn_f32x4_to_f16x4 as *const () as usize
}

/// Returns `true` for constant `extern "C"` host helper functions that NEVER
/// read or write `NativeContext` guest registers, so `lower_call` can keep
/// promoted guest registers live across the call.
fn is_pure_host_call(fn_addr: u64) -> bool {
    use crate::instructions::soft_float::jit as soft_float;
    use crate::instructions::{math_helper, native_interface};
    let addr = fn_addr as usize;
    #[cfg(target_arch = "x86_64")]
    {
        use crate::instructions::arm_fp_mode;
        if addr == arm_fp_mode::host_enter_arm_fp_mode as *const () as usize {
            return true;
        }
    }
    if addr == native_interface::get_cntfrq_el0 as *const () as usize
        || addr == native_interface::get_cntpct_el0 as *const () as usize
        || addr == native_interface::get_cntvct_el0 as *const () as usize
        || addr == soft_float::fcvtl_f16x4_to_f32x4 as *const () as usize
        || addr == soft_float::fcvtn_f32x4_to_f16x4 as *const () as usize
    {
        return true;
    }
    addr == math_helper::math_abs as *const () as usize
        || addr == math_helper::math_ceiling as *const () as usize
        || addr == math_helper::math_floor as *const () as usize
        || addr == math_helper::math_round as *const () as usize
        || addr == math_helper::math_truncate as *const () as usize
        || addr == math_helper::math_abs_f as *const () as usize
        || addr == math_helper::math_ceiling_f as *const () as usize
        || addr == math_helper::math_floor_f as *const () as usize
        || addr == math_helper::math_round_f as *const () as usize
        || addr == math_helper::math_truncate_f as *const () as usize
        || addr == math_helper::fp_compare_f32 as *const () as usize
        || addr == math_helper::fp_compare_f64 as *const () as usize
}

/// Lower a Call instruction.
///
/// Sources: `[address, arg0, arg1, ...]`
fn lower_call(
    cctx: &CompilerContext,
    cfg: &crate::translation::ControlFlowGraph,
    builder: &mut FunctionBuilder,
    state: &mut CodeGenState,
    op: &crate::intermediate_repr::OperationData,
    op_id: OperationId,
    dest_id: OperandId,
) -> Result<(), CodeGenError> {
    // Build the callee signature. Constant targets are Rust `extern "C"` host
    // helpers (`state.host_call_conv`, i.e. Win64 on Windows x64), whereas
    // dynamic targets inside a `GUEST_ABI` function are direct guest-to-guest
    // JIT calls (`SystemV` on x86_64 so `ctx_ptr` stays in `rdi`).
    let addr_src = op.get_source(0);
    let addr_op = cfg.operand(addr_src);
    let call_conv = if addr_op.kind != OperandKind::Constant
        && cctx.options.contains(CompilerOptions::GUEST_ABI)
        && cfg!(target_arch = "x86_64")
    {
        cranelift_codegen::isa::CallConv::SystemV
    } else {
        state.host_call_conv
    };
    let mut sig = cranelift_codegen::ir::Signature::new(call_conv);

    // Determine return type first (needed before arguments on Win64 where a
    // 16-byte `#[repr(C)]` `V128` return value injects a hidden `sret` pointer
    // as the very first parameter in RCX).
    let ret_is_v128 = !dest_id.is_none() && cfg.operand(dest_id).ty == OperandType::V128;

    // Resolve all argument values (skip source[0] which is the address).
    //
    // The callees are Rust `extern "C"` soft-fallback functions, and a `V128`
    // there is a `#[repr(C)]` pair of `u64`s (16 bytes):
    // - On System V x86_64 (Linux/macOS), an INTEGER-class 16-byte struct is
    //   passed in a pair of general registers and returned in `rax:rdx`.
    // - On Windows x86_64 (MSVC `win64` ABI), any struct larger than 8 bytes is
    //   passed by pointer to a caller-allocated 16-byte stack copy and returned
    //   via a hidden `sret` pointer passed as the first parameter (`RCX`, also
    //   returned in `RAX`).
    let mut arg_values = Vec::with_capacity(op.sources.len() + 1);
    #[cfg(all(target_os = "windows", target_arch = "x86_64"))]
    let win64_ret_slot = if ret_is_v128 {
        let slot = state.get_v128_call_slot(0, builder);
        let sret_ptr = builder.ins().stack_addr(types::I64, slot, 0);
        arg_values.push(sret_ptr);
        sig.params.push(AbiParam::new(types::I64));
        Some(slot)
    } else {
        None
    };

    #[cfg(all(target_os = "windows", target_arch = "x86_64"))]
    let mut win64_v128_arg_idx: usize = 0;

    for i in 1..op.sources.len() {
        let src = op.get_source(i);
        let val = resolve_operand(cfg, builder, state, src);
        if cfg.operand(src).ty == OperandType::V128 {
            #[cfg(all(target_os = "windows", target_arch = "x86_64"))]
            {
                let slot = state.get_v128_call_slot(1 + win64_v128_arg_idx, builder);
                win64_v128_arg_idx += 1;
                builder.ins().stack_store(val, slot, 0);
                let ptr = builder.ins().stack_addr(types::I64, slot, 0);
                arg_values.push(ptr);
                sig.params.push(AbiParam::new(types::I64));
            }
            #[cfg(not(all(target_os = "windows", target_arch = "x86_64")))]
            {
                let halves = vec_bitcast(builder, types::I64X2, val);
                arg_values.push(builder.ins().extractlane(halves, 0));
                arg_values.push(builder.ins().extractlane(halves, 1));
                sig.params.push(AbiParam::new(types::I64));
                sig.params.push(AbiParam::new(types::I64));
            }
        } else {
            arg_values.push(val);
            sig.params
                .push(AbiParam::new(to_cl_type(cfg.operand(src).ty)));
        }
    }

    if !dest_id.is_none() {
        let dest_ty = cfg.operand(dest_id).ty;
        if ret_is_v128 {
            #[cfg(all(target_os = "windows", target_arch = "x86_64"))]
            {
                sig.returns.push(AbiParam::new(types::I64));
            }
            #[cfg(not(all(target_os = "windows", target_arch = "x86_64")))]
            {
                sig.returns.push(AbiParam::new(types::I64));
                sig.returns.push(AbiParam::new(types::I64));
            }
        } else if dest_ty != OperandType::None {
            sig.returns.push(AbiParam::new(to_cl_type(dest_ty)));
        }
    }

    let sig_ref = builder.import_signature(sig);

    // Source[0] is the function address. Constant host helper pointers are
    // lowered relative to `NativeContext::host_fn_base` (`check_synchronization`)
    // so emitted native machine code is 100% ASLR-independent and directly
    // reusable across process runs in the on-disk PPTC cache.
    let addr_src = op.get_source(0);
    let addr_op = cfg.operand(addr_src);
    let addr_val = if addr_op.kind == OperandKind::Constant {
        emit_host_fn_addr(builder, state, addr_op.value)
    } else {
        resolve_operand(cfg, builder, state, addr_src)
    };

    // Flush dirty promoted guest registers to `NativeContext` only when the
    // callee can inspect them (SVC, synchronization checks, indirect guest calls,
    // SoftFloat FPSR), and reload them only when it can also change them. Pure
    // leaf helpers (counter reads, `math_helper` routines) do neither, which
    // keeps all guest registers live in host registers across the call. Skipping
    // the reload avoids redefining every promoted register, i.e. SSA phi bloat
    // wherever the call's block rejoins the hot path.
    let sync = (call_effect(cfg, op) != CallEffect::None).then(|| state.take_sync_point(op_id));
    if let Some(sync) = sync {
        flush_guest_registers(builder, state, sync.flush);
    }

    let call_inst = builder.ins().call_indirect(sig_ref, addr_val, &arg_values);

    if let Some(sync) = sync {
        reload_guest_registers(builder, state, sync.reload);
    }

    // Move rarely-taken helper calls (and their register flushes) out of line.
    if addr_op.kind == OperandKind::Constant && is_cold_host_call(addr_op.value) {
        if let Some(block) = builder.current_block() {
            builder.set_cold_block(block);
        }
    }

    // Extract return value.
    if !dest_id.is_none() {
        #[cfg(all(target_os = "windows", target_arch = "x86_64"))]
        if let Some(slot) = win64_ret_slot {
            let ret_val = builder.ins().stack_load(types::I8X16, slot, 0);
            define_dest(cfg, builder, state, dest_id, ret_val);
            _ = cctx;
            return Ok(());
        }
        let results = builder.inst_results(call_inst).to_vec();
        if ret_is_v128 && results.len() == 2 {
            let (e0, e1) = (results[0], results[1]);
            let lane0 = builder.ins().scalar_to_vector(types::I64X2, e0);
            let halves = builder.ins().insertlane(lane0, e1, 1);
            let ret_val = vec_bitcast(builder, types::I8X16, halves);
            define_dest(cfg, builder, state, dest_id, ret_val);
        } else if let Some(&ret_val) = results.first() {
            define_dest(cfg, builder, state, dest_id, ret_val);
        }
    }

    _ = cctx; // Used for potential future context pointer resolution.
    Ok(())
}

/// Lower a Compare-and-Swap instruction.
///
/// Sources: `[address, expected, new_value]`
fn lower_compare_and_swap(
    cfg: &crate::translation::ControlFlowGraph,
    builder: &mut FunctionBuilder,
    state: &mut CodeGenState,
    op: &crate::intermediate_repr::OperationData,
    inst: Instruction,
    dest_id: OperandId,
) -> Result<(), CodeGenError> {
    let addr = resolve_operand(cfg, builder, state, op.get_source(0));
    let mut expected = resolve_operand(cfg, builder, state, op.get_source(1));
    let mut new_val = resolve_operand(cfg, builder, state, op.get_source(2));

    let flags = cranelift_codegen::ir::MemFlags::new();

    // A sub-word compare-and-swap (`CompareAndSwap8`/`16`, used by `STLXRB`/`STLXRH`,
    // `CASB`/`CASH`) carries its operands as `I32` (the register representation), but
    // the atomic must act on exactly the target byte/halfword. A wider `atomic_cas`
    // reads the adjacent bytes too, so when a neighbour is non-zero the compare can
    // never match -- a store-exclusive retry loop (`LDAXRH`/`STLXRH`) then spins
    // forever. Narrow the operands to the real CAS width and zero-extend the old
    // value back to the `I32` destination.
    let narrow_ty = match inst {
        Instruction::CompareAndSwap8 => Some(types::I8),
        Instruction::CompareAndSwap16 => Some(types::I16),
        _ => None,
    };

    // A 128-bit pair compare-and-swap (`LDAXP`/`STXP`, `CASP`) carries its operands
    // as the `I8X16` register representation, but Cranelift's `atomic_cas` only
    // accepts scalar integers (lowering to `CMPXCHG16B` for `I128`). Reinterpret
    // the vector operands as `I128` for the CAS and the old value back to `I8X16`.
    let is_pair = builder.func.dfg.value_type(expected) == types::I8X16;
    // A lane-count-changing bitcast (`I8X16` <-> `I128`) needs an explicit byte
    // order; the guest register file is little-endian.
    let cast_flags = cranelift_codegen::ir::MemFlags::new().with_endianness(Endianness::Little);
    if is_pair {
        expected = builder.ins().bitcast(types::I128, cast_flags, expected);
        new_val = builder.ins().bitcast(types::I128, cast_flags, new_val);
    } else if let Some(ty) = narrow_ty {
        expected = builder.ins().ireduce(ty, expected);
        new_val = builder.ins().ireduce(ty, new_val);
    }

    // Cranelift's atomic_cas: addr, expected, replacement -> old_value
    let mut result = builder.ins().atomic_cas(flags, addr, expected, new_val);
    if is_pair {
        result = builder.ins().bitcast(types::I8X16, cast_flags, result);
    } else if narrow_ty.is_some() {
        let dest_ty = to_cl_type(cfg.operand(dest_id).ty);
        result = builder.ins().uextend(dest_ty, result);
    }
    define_dest(cfg, builder, state, dest_id, result);
    Ok(())
}

/// Lower an `AtomicRmw` / `AtomicRmw16` / `AtomicRmw8` instruction directly to
/// Cranelift's native `atomic_rmw` (single `XCHG`, `LOCK XADD`, or single-block
/// locked RMW).
///
/// Sources: `[address, operand, rmw_op_const]`
fn lower_atomic_rmw(
    cfg: &crate::translation::ControlFlowGraph,
    builder: &mut FunctionBuilder,
    state: &mut CodeGenState,
    op: &crate::intermediate_repr::OperationData,
    inst: Instruction,
    dest_id: OperandId,
) -> Result<(), CodeGenError> {
    let addr = resolve_operand(cfg, builder, state, op.get_source(0));
    let mut operand = resolve_operand(cfg, builder, state, op.get_source(1));
    let rmw_op_val = cfg.operand(op.get_source(2)).value;
    let cl_op = match AtomicRmwOp::from_u64(rmw_op_val) {
        Some(AtomicRmwOp::Add) => ClAtomicRmwOp::Add,
        Some(AtomicRmwOp::Xchg) => ClAtomicRmwOp::Xchg,
        Some(AtomicRmwOp::And) => ClAtomicRmwOp::And,
        Some(AtomicRmwOp::Or) => ClAtomicRmwOp::Or,
        Some(AtomicRmwOp::Xor) => ClAtomicRmwOp::Xor,
        None => {
            return Err(CodeGenError::InvalidOperand(format!(
                "unknown AtomicRmwOp discriminant: {rmw_op_val}"
            )));
        }
    };

    let narrow_ty = match inst {
        Instruction::AtomicRmw8 => Some(types::I8),
        Instruction::AtomicRmw16 => Some(types::I16),
        _ => None,
    };

    let access_ty = if let Some(ty) = narrow_ty {
        operand = builder.ins().ireduce(ty, operand);
        ty
    } else {
        builder.func.dfg.value_type(operand)
    };

    let flags = MemFlags::new();
    let mut result = builder
        .ins()
        .atomic_rmw(access_ty, flags, cl_op, addr, operand);

    if narrow_ty.is_some() && !dest_id.is_none() {
        let dest_ty = to_cl_type(cfg.operand(dest_id).ty);
        result = builder.ins().uextend(dest_ty, result);
    }
    define_dest(cfg, builder, state, dest_id, result);
    Ok(())
}

/// Lower a sign-extend operation.
fn lower_sign_extend(
    cfg: &crate::translation::ControlFlowGraph,
    builder: &mut FunctionBuilder,
    state: &mut CodeGenState,
    op: &crate::intermediate_repr::OperationData,
    dest_id: OperandId,
    from_bits: u32,
) -> Result<(), CodeGenError> {
    let s0 = op.get_source(0);
    let a = resolve_operand(cfg, builder, state, s0);

    let dest_ty = if dest_id.is_none() {
        types::I64
    } else {
        to_cl_type(cfg.operand(dest_id).ty)
    };

    // Narrow to the source width, then sign-extend to the destination width.
    // Each `ireduce`/`sextend` is only valid when the widths actually differ, so
    // a value already at the source width (e.g. `SignExtend32` of an `I32`, as
    // produced by `SMOV Xd, Vn.S[i]`) is passed through rather than fed to a
    // degenerate `ireduce`.
    let narrow_ty = match from_bits {
        8 => types::I8,
        16 => types::I16,
        _ => types::I32,
    };

    let narrowed = if builder.func.dfg.value_type(a).bits() > narrow_ty.bits() {
        builder.ins().ireduce(narrow_ty, a)
    } else {
        a
    };
    let result = if builder.func.dfg.value_type(narrowed).bits() < dest_ty.bits() {
        builder.ins().sextend(dest_ty, narrowed)
    } else {
        narrowed
    };
    define_dest(cfg, builder, state, dest_id, result);
    Ok(())
}

/// Lower a zero-extend operation.
fn lower_zero_extend(
    cfg: &crate::translation::ControlFlowGraph,
    builder: &mut FunctionBuilder,
    state: &mut CodeGenState,
    op: &crate::intermediate_repr::OperationData,
    dest_id: OperandId,
    from_bits: u32,
) -> Result<(), CodeGenError> {
    let s0 = op.get_source(0);
    let a = resolve_operand(cfg, builder, state, s0);

    let dest_ty = if dest_id.is_none() {
        types::I64
    } else {
        to_cl_type(cfg.operand(dest_id).ty)
    };

    let narrow_ty = match from_bits {
        8 => types::I8,
        16 => types::I16,
        _ => types::I32,
    };

    // Narrow the source to `narrow_ty`, then zero-extend to the destination
    // type. Each step is only valid when the widths actually differ, so an
    // already-correctly-sized value (e.g. `ZeroExtend32` of an `I32`) is passed
    // through rather than fed to a degenerate `ireduce`/`uextend`.
    let narrowed = resize_int(builder, a, narrow_ty);
    let result = resize_int(builder, narrowed, dest_ty);
    define_dest(cfg, builder, state, dest_id, result);
    Ok(())
}

/// Resize an integer value to `target` via `ireduce`/`uextend`, or pass it
/// through unchanged when it is already `target`.
fn resize_int(
    builder: &mut FunctionBuilder,
    value: Value,
    target: cranelift_codegen::ir::Type,
) -> Value {
    let cur = builder.func.dfg.value_type(value);
    if cur == target {
        value
    } else if cur.bits() > target.bits() {
        builder.ins().ireduce(target, value)
    } else {
        builder.ins().uextend(target, value)
    }
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use crate::intermediate_repr::*;
    use crate::translation::{CompilerContext, CompilerOptions, ControlFlowGraph};

    /// Helper: build a Cranelift ISA for the native host.
    fn native_isa() -> Arc<dyn TargetIsa> {
        use cranelift_codegen::settings::{self, Configurable};
        let mut flag_builder = settings::builder();
        flag_builder.set("opt_level", "speed").unwrap();
        flag_builder.enable("is_pic").unwrap();
        let isa_builder = cranelift_native::builder().unwrap();
        isa_builder
            .finish(settings::Flags::new(flag_builder))
            .unwrap()
    }

    /// Helper: build a minimal CFG with one block, compile it.
    fn compile_single_block<F>(
        arg_types: &[OperandType],
        ret_type: OperandType,
        build: F,
    ) -> Result<CompiledFunction, CodeGenError>
    where
        F: FnOnce(&mut Vec<OperandData>, &mut Vec<OperationData>, &mut BasicBlock),
    {
        let mut operands: Vec<OperandData> = Vec::new();
        let mut operations: Vec<OperationData> = Vec::new();
        let mut block = BasicBlock::new(0);

        build(&mut operands, &mut operations, &mut block);

        // Link operations into a list inside the block.
        #[allow(clippy::cast_possible_truncation)]
        for i in 0..operations.len() {
            let op_id = OperationId::new(i as u32);
            if i > 0 {
                operations[i].list_prev = OperationId::new((i - 1) as u32);
            }
            if i + 1 < operations.len() {
                operations[i].list_next = OperationId::new((i + 1) as u32);
            }
            if i == 0 {
                block.operations_first = op_id;
            }
            if i == operations.len() - 1 {
                block.operations_last = op_id;
            }
        }
        block.operations_count = operations.len() as u32;

        let blocks = vec![block];
        let entry = BasicBlockId::new(0);
        let cfg = ControlFlowGraph::new(operands, operations, blocks, entry, entry, entry, 1, 0);

        let cctx = CompilerContext {
            cfg,
            func_arg_types: arg_types.to_vec(),
            func_return_type: ret_type,
            options: CompilerOptions::empty(),
        };

        compile_with_isa(&cctx, native_isa())
    }

    /// Which registers `instruction` syncs when its only source is `source`.
    fn sync_of(instruction: Instruction, source: OperandData) -> (u128, u128, bool) {
        let op = OperationData {
            instruction,
            sources: vec![OperandId::new(0)],
            ..OperationData::default()
        };
        let entry = BasicBlockId::new(0);
        let block = BasicBlock::new(0);
        let cfg = ControlFlowGraph::new(
            vec![source],
            vec![op],
            vec![block],
            entry,
            entry,
            entry,
            1,
            0,
        );
        register_sync(&cfg, cfg.operation(OperationId::new(0)))
    }

    #[test]
    fn only_stopped_exits_drop_the_condition_flags() {
        let constant = |value| OperandData::new(OperandKind::Constant, OperandType::I64, value);
        let variable = OperandData::new(OperandKind::LocalVariable, OperandType::I64, 0);

        let (flushes, discards, reloads) = sync_of(Instruction::Return, constant(0));
        assert_eq!(flushes, !NZCV_REG_SLOTS, "everything else is written back");
        assert_eq!(discards, NZCV_REG_SLOTS);
        assert!(!reloads);

        let all = ALL_GUEST_REG_SLOTS;
        assert_eq!(
            sync_of(Instruction::Return, constant(0x1000)),
            (all, 0, false)
        );
        assert_eq!(
            sync_of(Instruction::Return, variable.clone()),
            (all, 0, false)
        );
        assert_eq!(
            sync_of(Instruction::GuestReturn, variable.clone()),
            (all, 0, false)
        );
        assert_eq!(sync_of(Instruction::GuestCall, variable), (all, 0, true));
    }

    #[test]
    fn nzcv_slots_are_the_four_condition_flags() {
        let flags = [PState::NFlag, PState::ZFlag, PState::CFlag, PState::VFlag];
        let slots = flags.into_iter().fold(0u128, |slots, flag| {
            let register = Register::new(flag as i32, RegisterType::Flag);
            slots | 1 << guest_reg_slot(register).expect("flags have a slot")
        });
        assert_eq!(slots, NZCV_REG_SLOTS);
    }

    #[test]
    fn compile_empty_void_function() {
        let result =
            compile_single_block(&[], OperandType::None, |operands, operations, _block| {
                _ = operands;
                operations.push(OperationData {
                    instruction: Instruction::Return,
                    sources: Vec::new(),
                    destinations: vec![OperandId::NONE],
                    ..OperationData::default()
                });
            });

        assert!(result.is_ok());
        let func = result.unwrap();
        assert!(!func.code().is_empty(), "compiled code should not be empty");
    }

    #[test]
    fn compile_identity_i64() {
        let result = compile_single_block(
            &[OperandType::I64],
            OperandType::I64,
            |operands, operations, _block| {
                operands.push(operand_factory::const_i32(0));
                operands.push(OperandData::new(
                    OperandKind::LocalVariable,
                    OperandType::I64,
                    0,
                ));

                operations.push(OperationData {
                    instruction: Instruction::LoadArgument,
                    destinations: vec![OperandId::new(1)],
                    sources: vec![OperandId::new(0)],
                    ..OperationData::default()
                });
                operations.push(OperationData {
                    instruction: Instruction::Return,
                    destinations: vec![OperandId::NONE],
                    sources: vec![OperandId::new(1)],
                    ..OperationData::default()
                });
            },
        );

        assert!(result.is_ok());
        assert_ne!(result.unwrap().code(), &[] as &[u8]);
    }

    #[test]
    fn compile_add_two_args() {
        let result = compile_single_block(
            &[OperandType::I64, OperandType::I64],
            OperandType::I64,
            |operands, operations, _block| {
                operands.push(operand_factory::const_i32(0));
                operands.push(operand_factory::const_i32(1));
                operands.push(OperandData::new(
                    OperandKind::LocalVariable,
                    OperandType::I64,
                    0,
                ));
                operands.push(OperandData::new(
                    OperandKind::LocalVariable,
                    OperandType::I64,
                    1,
                ));
                operands.push(OperandData::new(
                    OperandKind::LocalVariable,
                    OperandType::I64,
                    2,
                ));

                operations.push(OperationData {
                    instruction: Instruction::LoadArgument,
                    destinations: vec![OperandId::new(2)],
                    sources: vec![OperandId::new(0)],
                    ..OperationData::default()
                });
                operations.push(OperationData {
                    instruction: Instruction::LoadArgument,
                    destinations: vec![OperandId::new(3)],
                    sources: vec![OperandId::new(1)],
                    ..OperationData::default()
                });
                operations.push(OperationData {
                    instruction: Instruction::Add,
                    destinations: vec![OperandId::new(4)],
                    sources: vec![OperandId::new(2), OperandId::new(3)],
                    ..OperationData::default()
                });
                operations.push(OperationData {
                    instruction: Instruction::Return,
                    destinations: vec![OperandId::NONE],
                    sources: vec![OperandId::new(4)],
                    ..OperationData::default()
                });
            },
        );

        assert!(result.is_ok());
        assert_ne!(result.unwrap().code(), &[] as &[u8]);
    }

    #[test]
    fn type_mapping_is_correct() {
        assert_eq!(to_cl_type(OperandType::I32), types::I32);
        assert_eq!(to_cl_type(OperandType::I64), types::I64);
        assert_eq!(to_cl_type(OperandType::FP32), types::F32);
        assert_eq!(to_cl_type(OperandType::FP64), types::F64);
        assert_eq!(to_cl_type(OperandType::V128), types::I8X16);
    }

    #[test]
    fn comparison_mapping_round_trip() {
        for val in 0..=9 {
            let cmp = comparison_from_i32(val);
            let _ = to_int_cc(cmp);
            let _ = to_float_cc(cmp);
        }
    }
}
