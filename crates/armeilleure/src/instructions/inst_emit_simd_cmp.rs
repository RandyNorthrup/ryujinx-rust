// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! SIMD integer comparison instruction emitters (A64).
//!
//! Mirrors the integer comparison parts of C# `InstEmitSimdCmp`, plus the
//! scalar floating-point compares (`FCMP`/`FCMPE`/`FCCMP`/`FCCMPE`), which set
//! NZCV via the native `FPCompare` helper (the portable path C# uses when the
//! SSE fast-path is unavailable).

#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    clippy::many_single_char_names,
    clippy::missing_const_for_fn
)]

use crate::decoders::{OpCode, RegisterSize};
use crate::intermediate_repr::{BasicBlockFrequency, Intrinsic};
use crate::state::PState;
use crate::translation::ArmEmitterContext;

use super::inst_emit_flow_helper::emit_cond_branch;
use super::inst_emit_helper::{get_vec, set_flag};
use super::inst_emit_simd_helper::{
    X86_PCMPEQ_INSTRUCTION, X86_PCMPGT_INSTRUCTION, X86_PMAXU_INSTRUCTION, cmp_condition,
    emit_vector_extract_sx, emit_vector_insert, x86_get_all_elements_i32, x86_get_all_elements_i64,
    x86_get_scalar_i32, x86_get_scalar_i64,
};

// =========================================================================
// CMEQ (scalar / vector)
// =========================================================================

/// Emits the `CMEQ` (scalar) instruction.
///
/// # Panics
///
/// Panics if there is no current SIMD opcode.
pub fn emit_cmeq_s(ctx: &mut ArmEmitterContext) {
    emit_cmp_op(ctx, CmpKind::Equal, true);
}

/// Emits the `CMEQ` (vector) instruction.
///
/// # Panics
///
/// Panics if there is no current SIMD opcode.
pub fn emit_cmeq_v(ctx: &mut ArmEmitterContext) {
    let op = read_simd_cmp_op(ctx);

    let n = get_vec(ctx, op.rn as i32);
    let m = if let Some(rm) = op.rm {
        get_vec(ctx, rm as i32)
    } else {
        ctx.ctx.vector_zero()
    };

    let cmp_inst = X86_PCMPEQ_INSTRUCTION[op.size as usize];
    let mut res = ctx.ctx.add_intrinsic(cmp_inst, &[n, m]);

    if op.register_size == RegisterSize::Simd64 {
        res = ctx.ctx.vector_zero_upper64(res);
    }

    let d = get_vec(ctx, op.rd as i32);
    ctx.ctx.copy_to(d, res);
}

// =========================================================================
// CMGE (scalar / vector)
// =========================================================================

/// Emits the `CMGE` (scalar) instruction.
///
/// # Panics
///
/// Panics if there is no current SIMD opcode.
pub fn emit_cmge_s(ctx: &mut ArmEmitterContext) {
    emit_cmp_op(ctx, CmpKind::GreaterOrEqual, true);
}

/// Emits the `CMGE` (vector) instruction.
///
/// # Panics
///
/// Panics if there is no current SIMD opcode.
pub fn emit_cmge_v(ctx: &mut ArmEmitterContext) {
    let op = read_simd_cmp_op(ctx);

    let n = get_vec(ctx, op.rn as i32);
    let m = if let Some(rm) = op.rm {
        get_vec(ctx, rm as i32)
    } else {
        ctx.ctx.vector_zero()
    };

    // CMGE(n,m) = NOT(CMPGT(m,n))
    let cmp_inst = X86_PCMPGT_INSTRUCTION[op.size as usize];
    let mut res = ctx.ctx.add_intrinsic(cmp_inst, &[m, n]);
    let mask = x86_get_all_elements_i64(ctx, -1);
    res = ctx.ctx.add_intrinsic(Intrinsic::X86_PANDN, &[res, mask]);

    if op.register_size == RegisterSize::Simd64 {
        res = ctx.ctx.vector_zero_upper64(res);
    }

    let d = get_vec(ctx, op.rd as i32);
    ctx.ctx.copy_to(d, res);
}

// =========================================================================
// CMGT (scalar / vector)
// =========================================================================

/// Emits the `CMGT` (scalar) instruction.
///
/// # Panics
///
/// Panics if there is no current SIMD opcode.
pub fn emit_cmgt_s(ctx: &mut ArmEmitterContext) {
    emit_cmp_op(ctx, CmpKind::Greater, true);
}

/// Emits the `CMGT` (vector) instruction.
///
/// # Panics
///
/// Panics if there is no current SIMD opcode.
pub fn emit_cmgt_v(ctx: &mut ArmEmitterContext) {
    let op = read_simd_cmp_op(ctx);

    let n = get_vec(ctx, op.rn as i32);
    let m = if let Some(rm) = op.rm {
        get_vec(ctx, rm as i32)
    } else {
        ctx.ctx.vector_zero()
    };

    let cmp_inst = X86_PCMPGT_INSTRUCTION[op.size as usize];
    let mut res = ctx.ctx.add_intrinsic(cmp_inst, &[n, m]);

    if op.register_size == RegisterSize::Simd64 {
        res = ctx.ctx.vector_zero_upper64(res);
    }

    let d = get_vec(ctx, op.rd as i32);
    ctx.ctx.copy_to(d, res);
}

// =========================================================================
// CMHI (scalar / vector) -- unsigned higher
// =========================================================================

/// Emits the `CMHI` (scalar) instruction.
///
/// # Panics
///
/// Panics if there is no current SIMD opcode.
pub fn emit_cmhi_s(ctx: &mut ArmEmitterContext) {
    emit_cmp_op(ctx, CmpKind::GreaterUnsigned, true);
}

/// Emits the `CMHI` (vector) instruction.
///
/// # Panics
///
/// Panics if there is no current SIMD register opcode.
pub fn emit_cmhi_v(ctx: &mut ArmEmitterContext) {
    let op = read_simd_cmp_op(ctx);

    // For size < 3, we can use PMAXU + PCMPEQ + NOT trick
    if op.size < 3 {
        let n = get_vec(ctx, op.rn as i32);
        let m = get_vec(ctx, op.rm.expect("cmhi requires rm") as i32);

        let max_inst = X86_PMAXU_INSTRUCTION[op.size as usize];
        let mut res = ctx.ctx.add_intrinsic(max_inst, &[m, n]);

        let cmp_inst = X86_PCMPEQ_INSTRUCTION[op.size as usize];
        res = ctx.ctx.add_intrinsic(cmp_inst, &[res, m]);

        let mask = x86_get_all_elements_i64(ctx, -1);
        res = ctx.ctx.add_intrinsic(Intrinsic::X86_PANDN, &[res, mask]);

        if op.register_size == RegisterSize::Simd64 {
            res = ctx.ctx.vector_zero_upper64(res);
        }

        let d = get_vec(ctx, op.rd as i32);
        ctx.ctx.copy_to(d, res);
    } else {
        emit_cmp_op(ctx, CmpKind::GreaterUnsigned, false);
    }
}

// =========================================================================
// CMHS (scalar / vector) -- unsigned higher or same
// =========================================================================

/// Emits the `CMHS` (scalar) instruction.
///
/// # Panics
///
/// Panics if there is no current SIMD opcode.
pub fn emit_cmhs_s(ctx: &mut ArmEmitterContext) {
    emit_cmp_op(ctx, CmpKind::GreaterOrEqualUnsigned, true);
}

/// Emits the `CMHS` (vector) instruction.
///
/// # Panics
///
/// Panics if there is no current SIMD register opcode.
pub fn emit_cmhs_v(ctx: &mut ArmEmitterContext) {
    let op = read_simd_cmp_op(ctx);

    // For size < 3, use PMAXU(n,m) == n means n >= m unsigned
    if op.size < 3 {
        let n = get_vec(ctx, op.rn as i32);
        let m = get_vec(ctx, op.rm.expect("cmhs requires rm") as i32);

        let max_inst = X86_PMAXU_INSTRUCTION[op.size as usize];
        let mut res = ctx.ctx.add_intrinsic(max_inst, &[n, m]);

        let cmp_inst = X86_PCMPEQ_INSTRUCTION[op.size as usize];
        res = ctx.ctx.add_intrinsic(cmp_inst, &[res, n]);

        if op.register_size == RegisterSize::Simd64 {
            res = ctx.ctx.vector_zero_upper64(res);
        }

        let d = get_vec(ctx, op.rd as i32);
        ctx.ctx.copy_to(d, res);
    } else {
        emit_cmp_op(ctx, CmpKind::GreaterOrEqualUnsigned, false);
    }
}

// =========================================================================
// CMLE (scalar / vector) -- less or equal (against zero)
// =========================================================================

/// Emits the `CMLE` (scalar) instruction.
///
/// # Panics
///
/// Panics if there is no current SIMD opcode.
pub fn emit_cmle_s(ctx: &mut ArmEmitterContext) {
    emit_cmp_op(ctx, CmpKind::LessOrEqual, true);
}

/// Emits the `CMLE` (vector) instruction.
///
/// # Panics
///
/// Panics if there is no current SIMD opcode.
pub fn emit_cmle_v(ctx: &mut ArmEmitterContext) {
    let op = read_simd_cmp_op(ctx);

    let n = get_vec(ctx, op.rn as i32);
    let zero = ctx.ctx.vector_zero();

    // CMLE(n, 0) = NOT(CMPGT(n, 0))
    let cmp_inst = X86_PCMPGT_INSTRUCTION[op.size as usize];
    let mut res = ctx.ctx.add_intrinsic(cmp_inst, &[n, zero]);
    let mask = x86_get_all_elements_i64(ctx, -1);
    res = ctx.ctx.add_intrinsic(Intrinsic::X86_PANDN, &[res, mask]);

    if op.register_size == RegisterSize::Simd64 {
        res = ctx.ctx.vector_zero_upper64(res);
    }

    let d = get_vec(ctx, op.rd as i32);
    ctx.ctx.copy_to(d, res);
}

// =========================================================================
// CMLT (scalar / vector) -- less than (against zero)
// =========================================================================

/// Emits the `CMLT` (scalar) instruction.
///
/// # Panics
///
/// Panics if there is no current SIMD opcode.
pub fn emit_cmlt_s(ctx: &mut ArmEmitterContext) {
    emit_cmp_op(ctx, CmpKind::Less, true);
}

/// Emits the `CMLT` (vector) instruction.
///
/// # Panics
///
/// Panics if there is no current SIMD opcode.
pub fn emit_cmlt_v(ctx: &mut ArmEmitterContext) {
    let op = read_simd_cmp_op(ctx);

    let n = get_vec(ctx, op.rn as i32);
    let zero = ctx.ctx.vector_zero();

    // CMLT(n, 0) = CMPGT(0, n)
    let cmp_inst = X86_PCMPGT_INSTRUCTION[op.size as usize];
    let mut res = ctx.ctx.add_intrinsic(cmp_inst, &[zero, n]);

    if op.register_size == RegisterSize::Simd64 {
        res = ctx.ctx.vector_zero_upper64(res);
    }

    let d = get_vec(ctx, op.rd as i32);
    ctx.ctx.copy_to(d, res);
}

// =========================================================================
// CMTST (scalar / vector)
// =========================================================================

/// Emits the `CMTST` (scalar) instruction.
///
/// # Panics
///
/// Panics if there is no current SIMD register opcode.
pub fn emit_cmtst_s(ctx: &mut ArmEmitterContext) {
    emit_cmtst_op(ctx, true);
}

/// Emits the `CMTST` (vector) instruction.
///
/// # Panics
///
/// Panics if there is no current SIMD register opcode.
pub fn emit_cmtst_v(ctx: &mut ArmEmitterContext) {
    emit_cmtst_op(ctx, false);
}

// =========================================================================
// Private helpers
// =========================================================================

#[derive(Clone, Copy)]
enum CmpKind {
    Equal,
    Greater,
    GreaterOrEqual,
    GreaterUnsigned,
    GreaterOrEqualUnsigned,
    Less,
    LessOrEqual,
}

/// Scalar fallback for integer comparisons: extract, compare, insert mask.
fn emit_cmp_op(ctx: &mut ArmEmitterContext, kind: CmpKind, scalar: bool) {
    let op = read_simd_cmp_op(ctx);

    let mut res = ctx.ctx.vector_zero();
    let elems = if scalar { 1 } else { op.bytes_count >> op.size };
    let sz_mask = u64::MAX >> (64 - (8 << op.size));

    for index in 0..elems {
        let ne = emit_vector_extract_sx(ctx, op.rn, index, op.size);
        let me = if let Some(rm) = op.rm {
            emit_vector_extract_sx(ctx, rm, index, op.size)
        } else {
            ctx.ctx.const_i64(0)
        };

        let is_true = match kind {
            CmpKind::Equal => ctx.ctx.i_compare_equal(ne, me),
            CmpKind::Greater => ctx.ctx.i_compare_greater(ne, me),
            CmpKind::GreaterOrEqual => ctx.ctx.i_compare_greater_or_equal(ne, me),
            CmpKind::GreaterUnsigned => ctx.ctx.i_compare_greater_ui(ne, me),
            CmpKind::GreaterOrEqualUnsigned => ctx.ctx.i_compare_greater_or_equal_ui(ne, me),
            CmpKind::Less => ctx.ctx.i_compare_less(ne, me),
            CmpKind::LessOrEqual => ctx.ctx.i_compare_less_or_equal(ne, me),
        };

        let c_mask = ctx.ctx.const_i64(sz_mask as i64);
        let c_zero = ctx.ctx.const_i64(0);
        let mask = ctx.ctx.conditional_select(is_true, c_mask, c_zero);

        res = emit_vector_insert(ctx, res, mask, index, op.size);
    }

    let d = get_vec(ctx, op.rd as i32);
    ctx.ctx.copy_to(d, res);
}

fn emit_cmtst_op(ctx: &mut ArmEmitterContext, scalar: bool) {
    let op = read_simd_cmp_op(ctx);

    let n = get_vec(ctx, op.rn as i32);
    let m = get_vec(ctx, op.rm.expect("cmtst requires rm") as i32);

    // CMTST(n,m) = NOT(CMPEQ(n AND m, 0))
    let common = ctx.ctx.add_intrinsic(Intrinsic::X86_PAND, &[n, m]);
    let zero = ctx.ctx.vector_zero();
    let cmp_inst = X86_PCMPEQ_INSTRUCTION[op.size as usize];
    let none_set = ctx.ctx.add_intrinsic(cmp_inst, &[common, zero]);
    let mask = x86_get_all_elements_i64(ctx, -1);
    let mut res = ctx
        .ctx
        .add_intrinsic(Intrinsic::X86_PANDN, &[none_set, mask]);

    // The scalar form has a single 64-bit element.
    if scalar || op.register_size == RegisterSize::Simd64 {
        res = ctx.ctx.vector_zero_upper64(res);
    }

    let d = get_vec(ctx, op.rd as i32);
    ctx.ctx.copy_to(d, res);
}

struct SimdCmpOp {
    rd: u32,
    rn: u32,
    rm: Option<u32>,
    size: u32,
    register_size: RegisterSize,
    bytes_count: u32,
}

fn read_simd_cmp_op(ctx: &ArmEmitterContext) -> SimdCmpOp {
    let curr = ctx.curr_op.expect("no current opcode");
    let op = curr.as_a64();

    let rm = match op {
        OpCode::SimdReg(v) => Some(v.rm),
        _ => None,
    };

    SimdCmpOp {
        rd: op.simd_rd(),
        rn: op.simd_rn(),
        rm,
        size: op.simd_size(),
        register_size: op.register_size(),
        bytes_count: op.get_bytes_count(),
    }
}

// =========================================================================
// FCMP / FCMPE / FCCMP / FCCMPE -- scalar floating-point compare
// =========================================================================

/// `FCMP` (scalar) -- compare and set NZCV (quiet NaNs).
///
/// # Panics
///
/// Panics if there is no current opcode.
pub fn emit_fcmp_s(ctx: &mut ArmEmitterContext) {
    let (rn, rm, size, cmp_with_zero) = read_fcmp_op(ctx);
    emit_fp_compare_set_nzcv(ctx, rn, rm, size, cmp_with_zero, false);
}

/// `FCMPE` (scalar) -- compare and set NZCV (signalling NaNs).
///
/// # Panics
///
/// Panics if there is no current opcode.
pub fn emit_fcmpe_s(ctx: &mut ArmEmitterContext) {
    let (rn, rm, size, cmp_with_zero) = read_fcmp_op(ctx);
    emit_fp_compare_set_nzcv(ctx, rn, rm, size, cmp_with_zero, true);
}

/// `FCCMP` (scalar) -- conditional compare (quiet NaNs).
///
/// # Panics
///
/// Panics if there is no current opcode.
pub fn emit_fccmp_s(ctx: &mut ArmEmitterContext) {
    emit_fccmp_inner(ctx, false);
}

/// `FCCMPE` (scalar) -- conditional compare (signalling NaNs).
///
/// # Panics
///
/// Panics if there is no current opcode.
pub fn emit_fccmpe_s(ctx: &mut ArmEmitterContext) {
    emit_fccmp_inner(ctx, true);
}

/// Read `(rn, rm, size, cmp_with_zero)` from an `FCMP`/`FCMPE` opcode. The
/// `<Sn>, #0.0` form (compare against zero) is selected by bit 3.
fn read_fcmp_op(ctx: &ArmEmitterContext) -> (u32, u32, u32, bool) {
    let op = ctx.curr_op.as_ref().expect("no current opcode").as_a64();
    let cmp_with_zero = (op.raw_op_code() >> 3) & 1 != 0;
    (op.simd_rn(), op.simd_rm(), op.simd_size(), cmp_with_zero)
}

fn emit_fccmp_inner(ctx: &mut ArmEmitterContext, signal_nans: bool) {
    let (rn, rm, size, nzcv, cond) = {
        let op = ctx.curr_op.as_ref().expect("no current opcode").as_a64();
        match op {
            OpCode::SimdFcond(v) => (op.simd_rn(), v.rm, op.simd_size(), v.nzcv, v.cond),
            _ => panic!("emit_fccmp: expected SimdFcond opcode"),
        }
    };

    let lbl_true = ctx.ctx.label();
    let lbl_end = ctx.ctx.label();

    emit_cond_branch(ctx, lbl_true, cond);

    // False path: NZCV taken straight from the instruction's immediate.
    set_nzcv_from_imm(ctx, nzcv);
    ctx.ctx.branch(lbl_end);

    // True path: NZCV from the floating-point comparison.
    ctx.ctx.mark_label(lbl_true, BasicBlockFrequency::Default);
    emit_fp_compare_set_nzcv(ctx, rn, rm, size, false, signal_nans);

    ctx.ctx.mark_label(lbl_end, BasicBlockFrequency::Default);
}

/// Inline scalar `FCMP`/`FCMPE`/`FCCMP`/`FCCMPE` via `ARM64_FCMP_S` (lowered
/// directly to Cranelift `fcmp` -> x86 `ucomiss`/`ucomisd`, zero FFI call or
/// guest-register flush) and write the resulting `NZCV` nibble into `PState`.
fn emit_fp_compare_set_nzcv(
    ctx: &mut ArmEmitterContext,
    rn: u32,
    rm: u32,
    size: u32,
    cmp_with_zero: bool,
    signal_nans: bool,
) {
    let _ = signal_nans;
    // Halves (`ftype` 11) are compared as singles, which hold them exactly.
    let is_fp16 = size == 3;
    let is_fp32 = is_fp16 || (size & 1) == 0;
    let intr = if is_fp32 {
        Intrinsic::ARM64_FCMP_S
    } else {
        Intrinsic::from_raw(Intrinsic::ARM64_FCMP_S.raw() | (1 << Intrinsic::ARM64_V_SIZE_SHIFT))
    };

    let operand = |ctx: &mut ArmEmitterContext, reg: u32| {
        let value = get_vec(ctx, reg as i32);
        if is_fp16 {
            ctx.ctx.add_intrinsic(Intrinsic::X86_VCVTPH2PS, &[value])
        } else {
            value
        }
    };
    let n_vec = operand(ctx, rn);
    let m_arg = if cmp_with_zero {
        ctx.ctx.const_i32(0)
    } else {
        operand(ctx, rm)
    };

    // `ARM64_FCMP_S` returns NZCV in bits 31..28; shift right by 28 to form
    // the 0bNZCV nibble expected by `set_nzcv_from_value`.
    let raw_nzcv = ctx.ctx.add_intrinsic_int(intr, &[n_vec, m_arg]);
    let shift28 = ctx.ctx.const_i32(28);
    let nzcv = ctx.ctx.shift_right_ui(raw_nzcv, shift28);

    set_nzcv_from_value(ctx, nzcv);
}

/// Set the `PState` `NZCV` flags from a runtime `0bNZCV` nibble (`bit3 = N`,
/// `bit2 = Z`, `bit1 = C`, `bit0 = V`).
fn set_nzcv_from_value(ctx: &mut ArmEmitterContext, nzcv: crate::intermediate_repr::OperandId) {
    let one = ctx.ctx.const_i32(1);

    let v = ctx.ctx.bitwise_and(nzcv, one);
    set_flag(ctx, PState::VFlag, v);

    let shift1 = ctx.ctx.const_i32(1);
    let c = ctx.ctx.shift_right_ui(nzcv, shift1);
    let c = ctx.ctx.bitwise_and(c, one);
    set_flag(ctx, PState::CFlag, c);

    let shift2 = ctx.ctx.const_i32(2);
    let z = ctx.ctx.shift_right_ui(nzcv, shift2);
    let z = ctx.ctx.bitwise_and(z, one);
    set_flag(ctx, PState::ZFlag, z);

    let shift3 = ctx.ctx.const_i32(3);
    let n = ctx.ctx.shift_right_ui(nzcv, shift3);
    let n = ctx.ctx.bitwise_and(n, one);
    set_flag(ctx, PState::NFlag, n);
}

/// Set the `PState` `NZCV` flags from a constant `0bNZCV` nibble.
fn set_nzcv_from_imm(ctx: &mut ArmEmitterContext, nzcv: u32) {
    let v = ctx.ctx.const_i32((nzcv & 1) as i32);
    let c = ctx.ctx.const_i32(((nzcv >> 1) & 1) as i32);
    let z = ctx.ctx.const_i32(((nzcv >> 2) & 1) as i32);
    let n = ctx.ctx.const_i32(((nzcv >> 3) & 1) as i32);
    set_flag(ctx, PState::VFlag, v);
    set_flag(ctx, PState::CFlag, c);
    set_flag(ctx, PState::ZFlag, z);
    set_flag(ctx, PState::NFlag, n);
}

// =========================================================================
// FCMEQ / FCMGE / FCMGT / FCMLE / FCMLT  and  FACGE / FACGT (scalar / vector)
// =========================================================================

/// Shared SSE backend for the `AArch64` floating-point SIMD compares -- the
/// element-wise compares that write an all-ones/all-zero mask (distinct from the
/// scalar `FCMP` that sets `NZCV`). Mirrors C# `EmitSse2OrAvxCmpOpF`: emits the
/// packed `CMPPS`/`CMPPD` (or scalar `CMPSS`/`CMPSD`) with an SSE compare
/// predicate. C#'s AVX path uses the VEX `GreaterThan(Equal)` predicates
/// directly; our IR exposes only the legacy SSE predicates, so the greater-than
/// family is realised by swapping operands and comparing with `LESS_THAN` /
/// `LESS_THAN_OR_EQUAL` -- the NaN-correct identity `n > m  <=>  m < n` (both are
/// ordered, so a NaN operand yields `false` either way, matching `AArch64`). For
/// `FACGE`/`FACGT` (`absolute`) the sign bit of every lane is masked off first.
fn emit_fp_cmp_op(
    ctx: &mut ArmEmitterContext,
    predicate: i32,
    swap: bool,
    scalar: bool,
    absolute: bool,
) {
    let op = read_simd_cmp_op(ctx);
    let mut n = get_vec(ctx, op.rn as i32);
    let mut m = match op.rm {
        Some(rm) => get_vec(ctx, rm as i32),
        None => ctx.ctx.vector_zero(),
    };
    let size_f = op.size & 1; // 0 = single precision, 1 = double precision

    if absolute {
        if size_f == 0 {
            let mask = if scalar {
                x86_get_scalar_i32(ctx, i32::MAX)
            } else {
                x86_get_all_elements_i32(ctx, i32::MAX)
            };
            n = ctx.ctx.add_intrinsic(Intrinsic::X86_ANDPS, &[n, mask]);
            m = ctx.ctx.add_intrinsic(Intrinsic::X86_ANDPS, &[m, mask]);
        } else {
            let mask = if scalar {
                x86_get_scalar_i64(ctx, i64::MAX)
            } else {
                x86_get_all_elements_i64(ctx, i64::MAX)
            };
            n = ctx.ctx.add_intrinsic(Intrinsic::X86_ANDPD, &[n, mask]);
            m = ctx.ctx.add_intrinsic(Intrinsic::X86_ANDPD, &[m, mask]);
        }
    }

    let (a, b) = if swap { (m, n) } else { (n, m) };
    let cond = ctx.ctx.const_i32(predicate);
    let inst = if size_f == 0 {
        if scalar {
            Intrinsic::X86_CMPSS
        } else {
            Intrinsic::X86_CMPPS
        }
    } else if scalar {
        Intrinsic::X86_CMPSD
    } else {
        Intrinsic::X86_CMPPD
    };
    let mut res = ctx.ctx.add_intrinsic(inst, &[a, b, cond]);

    if scalar {
        res = if size_f == 0 {
            ctx.ctx.vector_zero_upper96(res)
        } else {
            ctx.ctx.vector_zero_upper64(res)
        };
    } else if op.register_size == RegisterSize::Simd64 {
        res = ctx.ctx.vector_zero_upper64(res);
    }

    let d = get_vec(ctx, op.rd as i32);
    ctx.ctx.copy_to(d, res);
}

/// Emits `FCMEQ` (scalar): `Rd = (Rn == Rm) ? -1 : 0` per lane.
pub fn emit_fcmeq_s(ctx: &mut ArmEmitterContext) {
    emit_fp_cmp_op(ctx, cmp_condition::EQUAL, false, true, false);
}

/// Emits `FCMEQ` (vector).
pub fn emit_fcmeq_v(ctx: &mut ArmEmitterContext) {
    emit_fp_cmp_op(ctx, cmp_condition::EQUAL, false, false, false);
}

/// Emits `FCMGE` (scalar): `n >= m` realised as `m <= n`.
pub fn emit_fcmge_s(ctx: &mut ArmEmitterContext) {
    emit_fp_cmp_op(ctx, cmp_condition::LESS_THAN_OR_EQUAL, true, true, false);
}

/// Emits `FCMGE` (vector).
pub fn emit_fcmge_v(ctx: &mut ArmEmitterContext) {
    emit_fp_cmp_op(ctx, cmp_condition::LESS_THAN_OR_EQUAL, true, false, false);
}

/// Emits `FCMGT` (scalar): `n > m` realised as `m < n`.
pub fn emit_fcmgt_s(ctx: &mut ArmEmitterContext) {
    emit_fp_cmp_op(ctx, cmp_condition::LESS_THAN, true, true, false);
}

/// Emits `FCMGT` (vector).
pub fn emit_fcmgt_v(ctx: &mut ArmEmitterContext) {
    emit_fp_cmp_op(ctx, cmp_condition::LESS_THAN, true, false, false);
}

/// Emits `FCMLE` (scalar, vs zero): `n <= m`.
pub fn emit_fcmle_s(ctx: &mut ArmEmitterContext) {
    emit_fp_cmp_op(ctx, cmp_condition::LESS_THAN_OR_EQUAL, false, true, false);
}

/// Emits `FCMLE` (vector, vs zero).
pub fn emit_fcmle_v(ctx: &mut ArmEmitterContext) {
    emit_fp_cmp_op(ctx, cmp_condition::LESS_THAN_OR_EQUAL, false, false, false);
}

/// Emits `FCMLT` (scalar, vs zero): `n < m`.
pub fn emit_fcmlt_s(ctx: &mut ArmEmitterContext) {
    emit_fp_cmp_op(ctx, cmp_condition::LESS_THAN, false, true, false);
}

/// Emits `FCMLT` (vector, vs zero).
pub fn emit_fcmlt_v(ctx: &mut ArmEmitterContext) {
    emit_fp_cmp_op(ctx, cmp_condition::LESS_THAN, false, false, false);
}

/// Emits `FACGE` (scalar): `|n| >= |m|` realised as `|m| <= |n|`.
pub fn emit_facge_s(ctx: &mut ArmEmitterContext) {
    emit_fp_cmp_op(ctx, cmp_condition::LESS_THAN_OR_EQUAL, true, true, true);
}

/// Emits `FACGE` (vector).
pub fn emit_facge_v(ctx: &mut ArmEmitterContext) {
    emit_fp_cmp_op(ctx, cmp_condition::LESS_THAN_OR_EQUAL, true, false, true);
}

/// Emits `FACGT` (scalar): `|n| > |m|` realised as `|m| < |n|`.
pub fn emit_facgt_s(ctx: &mut ArmEmitterContext) {
    emit_fp_cmp_op(ctx, cmp_condition::LESS_THAN, true, true, true);
}

/// Emits `FACGT` (vector).
pub fn emit_facgt_v(ctx: &mut ArmEmitterContext) {
    emit_fp_cmp_op(ctx, cmp_condition::LESS_THAN, true, false, true);
}
