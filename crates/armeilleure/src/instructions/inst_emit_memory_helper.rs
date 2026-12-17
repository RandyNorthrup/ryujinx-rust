// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! Memory instruction helpers.
//!
//! Mirrors the C# `InstEmitMemoryHelper` class. Provides the core
//! load/store primitives used by all memory emitter files.
//!
//! Page-table walk and slow-path fallback logic is stubbed. Functions
//! currently emit direct host-mapped loads/stores (the simplest path).
//! NOTE: Port `EmitPtPointerLoad` with full multi-level page-table walk,
//! host-tracked and software-fault paths once the memory manager is ported
//! (milestone M2.8+).

#![allow(
    dead_code,
    clippy::cast_possible_wrap,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::missing_const_for_fn
)]

use crate::decoders::{OpCode, OpCode32, OpCode32Simd, ShiftType};
use crate::intermediate_repr::{OperandId, OperandType};
use crate::state::NativeContext;
use crate::translation::{ArmEmitterContext, CurrOp};

use super::inst_emit_alu_helper::{get_asr_c, get_lsl_c, get_lsr_c, get_ror_c, get_rrx_c};
use super::inst_emit_helper::{
    get_int_a32, get_int_or_zr, get_vec, get_vec_a32, set_int_a32, set_int_or_zr,
};

// =========================================================================
// Constants
// =========================================================================

const PAGE_BITS: i32 = 12;
#[allow(unused)]
const PAGE_MASK: i32 = (1 << PAGE_BITS) - 1;

// =========================================================================
// Extension mode (private)
// =========================================================================

#[derive(Clone, Copy, PartialEq, Eq)]
enum Extension {
    Zx,
    Sx32,
    Sx64,
}

// =========================================================================
// Public load/store API
// =========================================================================

/// Zero-extending load.
pub fn emit_load_zx(ctx: &mut ArmEmitterContext, address: OperandId, rt: i32, size: i32) {
    emit_load(ctx, address, Extension::Zx, rt, size);
}

/// Sign-extending load to 32-bit.
pub fn emit_load_sx32(ctx: &mut ArmEmitterContext, address: OperandId, rt: i32, size: i32) {
    emit_load(ctx, address, Extension::Sx32, rt, size);
}

/// Sign-extending load to 64-bit.
pub fn emit_load_sx64(ctx: &mut ArmEmitterContext, address: OperandId, rt: i32, size: i32) {
    emit_load(ctx, address, Extension::Sx64, rt, size);
}

/// Store integer or SIMD register to memory.
pub fn emit_store(ctx: &mut ArmEmitterContext, address: OperandId, rt: i32, size: i32) {
    let is_simd = is_simd(ctx);

    assert!(
        ((size as u32) <= if is_simd { 4 } else { 3 }),
        "size out of range"
    );

    if is_simd {
        emit_write_vector(ctx, address, rt, 0, size);
    } else {
        emit_write_int(ctx, address, rt, size);
    }
}

/// Load a single element from memory into a vector lane.
pub fn emit_load_simd(
    ctx: &mut ArmEmitterContext,
    address: OperandId,
    vector: OperandId,
    rt: i32,
    elem: i32,
    size: i32,
) {
    emit_read_vector(ctx, address, vector, rt, elem, size);
}

/// Store a single element from a vector lane to memory.
pub fn emit_store_simd(
    ctx: &mut ArmEmitterContext,
    address: OperandId,
    rt: i32,
    elem: i32,
    size: i32,
) {
    emit_write_vector(ctx, address, rt, elem, size);
}

// =========================================================================
// Public integer read/write helpers
// =========================================================================

/// Read an integer value from memory, returning the result.
///
/// Simplified: emits a direct load (host-mapped style).
/// NOTE: Page-table walk with slow-path fallback to be ported (M2.8+).
pub fn emit_read_int(ctx: &mut ArmEmitterContext, address: OperandId, size: i32) -> OperandId {
    // Simplified: direct load without page-table walk.
    let phys_addr = emit_pt_pointer_load(ctx, address, size);

    match size {
        0 => ctx.ctx.load8(phys_addr),
        1 => ctx.ctx.load16(phys_addr),
        2 => ctx.ctx.load(OperandType::I32, phys_addr),
        3 => ctx.ctx.load(OperandType::I64, phys_addr),
        _ => panic!("emit_read_int: invalid size {size}"),
    }
}

/// Read an integer value aligned, without slow path.
///
/// Used by exclusive loads and other paths that need simpler codegen.
pub fn emit_read_int_aligned(
    ctx: &mut ArmEmitterContext,
    address: OperandId,
    size: i32,
) -> OperandId {
    assert!((size as u32) <= 4, "size out of range");

    let phys_addr = emit_pt_pointer_load(ctx, address, size);

    match size {
        0 => ctx.ctx.load8(phys_addr),
        1 => ctx.ctx.load16(phys_addr),
        2 => ctx.ctx.load(OperandType::I32, phys_addr),
        3 => ctx.ctx.load(OperandType::I64, phys_addr),
        _ => ctx.ctx.load(OperandType::V128, phys_addr),
    }
}

/// Write an integer value aligned, without slow path.
pub fn emit_write_int_aligned(
    ctx: &mut ArmEmitterContext,
    address: OperandId,
    value: OperandId,
    size: i32,
) {
    assert!((size as u32) <= 4, "size out of range");

    let phys_addr = emit_pt_pointer_load(ctx, address, size);

    let value = if size < 3 && ctx.ctx.operand(value).ty == OperandType::I64 {
        ctx.ctx.convert_i64_to_i32(value)
    } else {
        value
    };

    match size {
        0 => ctx.ctx.store8(phys_addr, value),
        1 => ctx.ctx.store16(phys_addr, value),
        _ => ctx.ctx.store(phys_addr, value),
    }
}

// =========================================================================
// Page-table pointer (simplified stub)
// =========================================================================

/// Translate a virtual address to a physical pointer.
///
/// Simplified: returns the address unchanged (host-mapped mode).
/// NOTE: Port full multi-level page-table walk with slow-path
/// branching, host-tracked mode, PTC support, etc. (M2.8+).
pub fn emit_pt_pointer_load(
    ctx: &mut ArmEmitterContext,
    address: OperandId,
    _size: i32,
) -> OperandId {
    emit_host_mapped_pointer(ctx, address)
}

/// Get a host-mapped pointer for the given address.
///
/// Simplified: returns `base + address` where base is loaded from arg0.
/// NOTE: Address masking for `AddressSpaceBits`, PTC symbol support to be ported.
pub fn emit_host_mapped_pointer(ctx: &mut ArmEmitterContext, address: OperandId) -> OperandId {
    // Host-mapped translation: host_ptr = memory_base + guest_va, where
    // `memory_base` lives in the NativeContext (function argument 0). A
    // `memory_base` of 0 is an identity mapping (guest_va == host_va), which is
    // the previous behaviour. AArch32 addresses are I32 and must be zero-extended
    // to I64 before adding to the 64-bit host memory base.
    let addr64 = if ctx.ctx.operand(address).ty == OperandType::I32 {
        ctx.ctx.zero_extend32(OperandType::I64, address)
    } else {
        address
    };
    let native_ctx = ctx.ctx.load_argument(OperandType::I64, 0);
    let base_offset = ctx
        .ctx
        .const_i64(NativeContext::memory_base_offset() as i64);
    let base_ptr = ctx.ctx.add(native_ctx, base_offset);
    let base = ctx.ctx.load(OperandType::I64, base_ptr);
    ctx.ctx.add(base, addr64)
}

// =========================================================================
// A32 memory operand helpers
// =========================================================================

/// Get the memory operand `M` for an A32 / Thumb memory instruction.
///
/// Dispatches based on the opcode type:
/// - `MemRsImm` -> register shifted by immediate
/// - `MemReg` -> register
/// - `MemImm`/`MemImm8`/`MemImm12`/`MemImm8D`/`MemImm5`/`MemLit`/`MemSp` -> immediate
/// - `SimdMemImm` -> immediate
pub fn get_mem_m(ctx: &mut ArmEmitterContext, set_carry: bool) -> OperandId {
    let curr = ctx.curr_op.expect("no current opcode");

    match &curr {
        CurrOp::A32(op) => match op {
            OpCode32::MemRsImm(v) => {
                get_m_shifted_by_immediate(ctx, v.rm, v.mem.immediate, v.shift_type, set_carry)
            }
            OpCode32::MemReg(v) => get_int_a32(ctx, v.rm as i32),
            OpCode32::MemImm(v) => ctx.ctx.const_i32(v.mem.immediate),
            OpCode32::MemImm8(v) => ctx.ctx.const_i32(v.mem.immediate),
            _ => panic!("get_mem_m: unexpected A32 opcode variant"),
        },
        CurrOp::A32Simd(op) => match op {
            OpCode32Simd::SimdMemImm(v) => ctx.ctx.const_i32(v.immediate),
            _ => panic!("get_mem_m: unexpected A32Simd opcode variant"),
        },
        CurrOp::T16(op) => {
            use crate::decoders::OpCodeT16;
            match op {
                OpCodeT16::MemImm5(v) => ctx.ctx.const_i32(v.immediate),
                OpCodeT16::MemLit(v) => ctx.ctx.const_i32(v.immediate),
                OpCodeT16::MemSp(v) => ctx.ctx.const_i32(v.immediate),
                OpCodeT16::MemReg(v) => get_int_a32(ctx, v.rm as i32),
                _ => panic!("get_mem_m: unexpected T16 opcode variant"),
            }
        }
        CurrOp::T32(op) => {
            use crate::decoders::OpCodeT32;
            match op {
                OpCodeT32::MemRsImm(v) => get_m_shifted_by_immediate(
                    ctx,
                    v.rm,
                    v.immediate as i32,
                    v.shift_type(),
                    set_carry,
                ),
                OpCodeT32::MemImm8(v) => ctx.ctx.const_i32(v.immediate),
                OpCodeT32::MemImm12(v) => ctx.ctx.const_i32(v.immediate),
                OpCodeT32::MemImm8D(v) => ctx.ctx.const_i32(v.immediate),
                _ => panic!("get_mem_m: unexpected T32 opcode variant"),
            }
        }
        CurrOp::A64(_) => panic!("get_mem_m: unexpected A64 CurrOp variant"),
    }
}

/// Get a register value shifted by an immediate, with optional carry update.
///
/// Mirrors the C# `GetMShiftedByImmediate` method.
pub fn get_m_shifted_by_immediate(
    ctx: &mut ArmEmitterContext,
    rm: u32,
    immediate: i32,
    shift_type: ShiftType,
    set_carry: bool,
) -> OperandId {
    let m = get_int_a32(ctx, rm as i32);

    let mut shift = immediate;

    if shift == 0 {
        match shift_type {
            ShiftType::Lsr | ShiftType::Asr => shift = 32,
            ShiftType::Ror => shift = 1,
            ShiftType::Lsl => {}
        }
    }

    if shift == 0 {
        return m;
    }

    // Carry output is never consumed in the memory-operand context, so the
    // shift helpers below always run with carry disabled regardless of the
    // shared `set_carry` parameter.
    let _ = set_carry;
    let do_carry = false;

    match shift_type {
        ShiftType::Lsl => get_lsl_c(ctx, m, do_carry, shift),
        ShiftType::Lsr => get_lsr_c(ctx, m, do_carry, shift),
        ShiftType::Asr => get_asr_c(ctx, m, do_carry, shift),
        ShiftType::Ror => {
            if immediate != 0 {
                get_ror_c(ctx, m, do_carry, shift)
            } else {
                get_rrx_c(ctx, m, do_carry)
            }
        }
    }
}

// =========================================================================
// Private helpers
// =========================================================================

/// Check if the current opcode is a SIMD type that uses vector registers
/// for memory operations (but not multi-struct or single-struct forms).
fn is_simd(ctx: &ArmEmitterContext) -> bool {
    let curr = ctx.curr_op.expect("no current opcode");

    match &curr {
        CurrOp::A64(op) => matches!(
            op,
            OpCode::SimdImm(_)
                | OpCode::SimdReg(_)
                | OpCode::SimdRegElem(_)
                | OpCode::SimdRegElemF(_)
                | OpCode::SimdCvt(_)
                | OpCode::SimdIns(_)
                | OpCode::SimdFcond(_)
                | OpCode::SimdFmov(_)
                | OpCode::SimdExt(_)
                | OpCode::SimdShImm(_)
                | OpCode::SimdTbl(_)
                | OpCode::SimdMemImm(_)
                | OpCode::SimdMemLit(_)
                | OpCode::SimdMemPair(_)
                | OpCode::SimdMemReg(_)
        ),
        // A32 SIMD memory ops are considered SIMD.
        CurrOp::A32Simd(_) => true,
        _ => false,
    }
}

/// Get an integer register using the appropriate A32/A64 accessor.
fn get_int(ctx: &mut ArmEmitterContext, rt: i32) -> OperandId {
    let curr = ctx.curr_op.expect("no current opcode");
    match &curr {
        CurrOp::A32(_) | CurrOp::A32Simd(_) | CurrOp::T16(_) | CurrOp::T32(_) => {
            get_int_a32(ctx, rt)
        }
        CurrOp::A64(_) => get_int_or_zr(ctx, rt),
    }
}

/// Set an integer register using the appropriate A32/A64 accessor.
fn set_int(ctx: &mut ArmEmitterContext, rt: i32, value: OperandId) {
    let curr = ctx.curr_op.expect("no current opcode");
    match &curr {
        CurrOp::A32(_) | CurrOp::A32Simd(_) | CurrOp::T16(_) | CurrOp::T32(_) => {
            set_int_a32(ctx, rt, value);
        }
        CurrOp::A64(_) => set_int_or_zr(ctx, rt, value),
    }
}

/// Get a vector register appropriate for the current arch.
fn get_vec_for_arch(ctx: &mut ArmEmitterContext, rt: i32) -> OperandId {
    let curr = ctx.curr_op.expect("no current opcode");
    match &curr {
        CurrOp::A32(_) | CurrOp::A32Simd(_) | CurrOp::T16(_) | CurrOp::T32(_) => {
            get_vec_a32(ctx, rt)
        }
        CurrOp::A64(_) => get_vec(ctx, rt),
    }
}

/// Core load implementation.
fn emit_load(ctx: &mut ArmEmitterContext, address: OperandId, ext: Extension, rt: i32, size: i32) {
    let is_simd = is_simd(ctx);

    assert!(
        ((size as u32) <= if is_simd { 4 } else { 3 }),
        "size out of range"
    );

    if is_simd {
        let zero = ctx.ctx.vector_zero();
        emit_read_vector(ctx, address, zero, rt, 0, size);
    } else {
        emit_read_int_to_reg(ctx, address, rt, size);
    }

    // Sign-extend for non-SIMD loads (but not for A32 PC writes).
    if !is_simd {
        let is_a32_pc = matches!(
            ctx.curr_op.expect("no current opcode"),
            CurrOp::A32(_) | CurrOp::A32Simd(_) | CurrOp::T16(_) | CurrOp::T32(_)
        ) && rt == crate::state::RegisterAlias::AARCH32_PC;

        if !is_a32_pc {
            let value = get_int(ctx, rt);

            let extended = match ext {
                Extension::Sx32 | Extension::Sx64 => {
                    let dest_type = if ext == Extension::Sx64 {
                        OperandType::I64
                    } else {
                        OperandType::I32
                    };

                    match size {
                        0 => ctx.ctx.sign_extend8(dest_type, value),
                        1 => ctx.ctx.sign_extend16(dest_type, value),
                        2 => ctx.ctx.sign_extend32(dest_type, value),
                        _ => return,
                    }
                }
                Extension::Zx => return,
            };

            set_int(ctx, rt, extended);
        }
    }
}

/// Read from memory and set integer register.
fn emit_read_int_to_reg(ctx: &mut ArmEmitterContext, address: OperandId, rt: i32, size: i32) {
    let phys_addr = emit_pt_pointer_load(ctx, address, size);

    let value = match size {
        0 => ctx.ctx.load8(phys_addr),
        1 => ctx.ctx.load16(phys_addr),
        2 => ctx.ctx.load(OperandType::I32, phys_addr),
        3 => ctx.ctx.load(OperandType::I64, phys_addr),
        _ => panic!("emit_read_int_to_reg: invalid size {size}"),
    };

    set_int(ctx, rt, value);
}

/// Read from memory into a vector register lane.
fn emit_read_vector(
    ctx: &mut ArmEmitterContext,
    address: OperandId,
    vector: OperandId,
    rt: i32,
    elem: i32,
    size: i32,
) {
    let phys_addr = emit_pt_pointer_load(ctx, address, size);

    let value = match size {
        0 => {
            let loaded = ctx.ctx.load8(phys_addr);
            ctx.ctx.vector_insert8(vector, loaded, elem)
        }
        1 => {
            let loaded = ctx.ctx.load16(phys_addr);
            ctx.ctx.vector_insert16(vector, loaded, elem)
        }
        2 => {
            let loaded = ctx.ctx.load(OperandType::I32, phys_addr);
            ctx.ctx.vector_insert(vector, loaded, elem)
        }
        3 => {
            let loaded = ctx.ctx.load(OperandType::I64, phys_addr);
            ctx.ctx.vector_insert(vector, loaded, elem)
        }
        4 => ctx.ctx.load(OperandType::V128, phys_addr),
        _ => panic!("emit_read_vector: invalid size {size}"),
    };

    let d = get_vec_for_arch(ctx, rt);
    ctx.ctx.copy_to(d, value);
}

/// Write an integer register to memory.
fn emit_write_int(ctx: &mut ArmEmitterContext, address: OperandId, rt: i32, size: i32) {
    let phys_addr = emit_pt_pointer_load(ctx, address, size);

    let value = get_int(ctx, rt);
    let value = if size < 3 && ctx.ctx.operand(value).ty == OperandType::I64 {
        ctx.ctx.convert_i64_to_i32(value)
    } else {
        value
    };

    match size {
        0 => ctx.ctx.store8(phys_addr, value),
        1 => ctx.ctx.store16(phys_addr, value),
        2 | 3 => ctx.ctx.store(phys_addr, value),
        _ => panic!("emit_write_int: invalid size {size}"),
    }
}

/// Write a vector register lane to memory.
fn emit_write_vector(
    ctx: &mut ArmEmitterContext,
    address: OperandId,
    rt: i32,
    elem: i32,
    size: i32,
) {
    let phys_addr = emit_pt_pointer_load(ctx, address, size);

    let value = get_vec_for_arch(ctx, rt);

    match size {
        0 => {
            let extracted = ctx.ctx.vector_extract8(value, elem);
            ctx.ctx.store8(phys_addr, extracted);
        }
        1 => {
            let extracted = ctx.ctx.vector_extract16(value, elem);
            ctx.ctx.store16(phys_addr, extracted);
        }
        2 => {
            let extracted = ctx.ctx.vector_extract(OperandType::I32, value, elem);
            ctx.ctx.store(phys_addr, extracted);
        }
        3 => {
            let extracted = ctx.ctx.vector_extract(OperandType::I64, value, elem);
            ctx.ctx.store(phys_addr, extracted);
        }
        4 => {
            ctx.ctx.store(phys_addr, value);
        }
        _ => panic!("emit_write_vector: invalid size {size}"),
    }
}
