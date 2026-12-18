// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! A32 SIMD helper functions for element-wise and SIMD-register operations.
//!
//! Ported from `InstEmitSimdHelper32.cs`.
//!
//! Provides:
//! - Quadword register index computation (Qd/Qn/Qm, Id/In/Im, Fd/Fn/Fm)
//! - Scalar extract/insert for VFP registers
//! - Element-wise unary/binary/ternary operations (integer and FP)
//! - SIMD whole-register intrinsic operations with doubleword handling
//! - Utility functions for register manipulation

#![allow(
    dead_code,
    clippy::cast_possible_wrap,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::many_single_char_names,
    clippy::missing_const_for_fn,
    clippy::needless_pass_by_ref_mut,
    clippy::redundant_pub_crate,
    clippy::similar_names,
    clippy::too_many_arguments,
    clippy::too_many_lines,
    clippy::doc_markdown,
    clippy::match_same_arms
)]

use crate::decoders::{OpCode32Simd, RegisterSize};
use crate::intermediate_repr::{Intrinsic, OperandId, OperandType};
use crate::translation::ArmEmitterContext;

use super::inst_emit_helper::get_vec_a32;
use super::inst_emit_simd_helper::emit_vector_insert;

// =========================================================================
// Quadword index helpers
// =========================================================================

/// Compute the quadword register index and element sub-index for an A32
/// SIMD register, given the raw register index and register size.
///
/// Returns `(quadword_index, subindex)`.
pub(crate) fn get_quadword_and_subindex(index: u32, size: RegisterSize) -> (i32, i32) {
    match size {
        RegisterSize::Simd128 => ((index >> 1) as i32, 0),
        RegisterSize::Simd64 | RegisterSize::Int64 => ((index >> 1) as i32, (index & 1) as i32),
        RegisterSize::Int32 => ((index >> 2) as i32, (index & 3) as i32),
    }
}

/// Compute the quadword register index.
fn quadword_index(v: u32, size: RegisterSize) -> i32 {
    get_quadword_and_subindex(v, size).0
}

/// Compute the element sub-index within the quadword.
fn quadword_subindex(v: u32, size: RegisterSize) -> i32 {
    get_quadword_and_subindex(v, size).1
}

/// Compute the integer element starting index (Id/In/Im).
fn int_subindex(v: u32, size: u32, register_size: RegisterSize) -> i32 {
    quadword_subindex(v, register_size) << (3u32.wrapping_sub(size) as i32)
}

/// Compute the FP element starting index (Fd/Fn/Fm).
fn fp_subindex(v: u32, size: u32, register_size: RegisterSize) -> i32 {
    quadword_subindex(v, register_size) << (1u32.wrapping_sub(size & 1) as i32)
}

/// Get the byte count for a register size.
fn bytes_count(register_size: RegisterSize) -> i32 {
    match register_size {
        RegisterSize::Int32 => 4,
        RegisterSize::Int64 | RegisterSize::Simd64 => 8,
        RegisterSize::Simd128 => 16,
    }
}

// =========================================================================
// A32 opcode view types
// =========================================================================

/// Decoded fields from an A32 SIMD opcode (base: vd, vm, size, q).
pub(crate) struct A32SimdOp {
    pub vd: u32,
    pub vm: u32,
    pub size: u32,
    pub q: bool,
    pub f: bool,
    pub u_flag: bool,
    pub register_size: RegisterSize,
    pub qd: i32,
    pub qm: i32,
    pub id: i32,
    pub im: i32,
    pub fd: i32,
    pub fm: i32,
    pub bytes_count: i32,
}

impl A32SimdOp {
    fn new(
        vd: u32,
        vm: u32,
        size: u32,
        q: bool,
        f: bool,
        u_flag: bool,
        register_size: RegisterSize,
    ) -> Self {
        Self {
            vd,
            vm,
            size,
            q,
            f,
            u_flag,
            register_size,
            qd: quadword_index(vd, register_size),
            qm: quadword_index(vm, register_size),
            id: int_subindex(vd, size, register_size),
            im: int_subindex(vm, size, register_size),
            fd: fp_subindex(vd, size, register_size),
            fm: fp_subindex(vm, size, register_size),
            bytes_count: bytes_count(register_size),
        }
    }
}

/// Decoded fields from an A32 SIMD register opcode (adds vn).
pub(crate) struct A32SimdRegOp {
    pub base: A32SimdOp,
    pub vn: u32,
    pub qn: i32,
    pub in_: i32,
    pub fn_: i32,
}

impl A32SimdRegOp {
    fn new(base: A32SimdOp, vn: u32) -> Self {
        Self {
            qn: quadword_index(vn, base.register_size),
            in_: int_subindex(vn, base.size, base.register_size),
            fn_: fp_subindex(vn, base.size, base.register_size),
            base,
            vn,
        }
    }
}

// =========================================================================
// Opcode extraction helpers
// =========================================================================

/// Read the base A32 SIMD fields from the current opcode.
pub(crate) fn read_a32_simd(ctx: &ArmEmitterContext) -> A32SimdOp {
    let curr = ctx.curr_op.expect("no current opcode");
    let op = curr.as_a32_simd();
    match op {
        OpCode32Simd::Simd(d)
        | OpCode32Simd::SimdCmpZ(d)
        | OpCode32Simd::SimdSqrte(d)
        | OpCode32Simd::SimdMovn(d) => {
            A32SimdOp::new(d.vd, d.vm, d.size, d.q, d.f, d.u_flag, d.register_size)
        }
        OpCode32Simd::SimdReg(d) | OpCode32Simd::SimdBinary(d) | OpCode32Simd::SimdRegWide(d) => {
            A32SimdOp::new(
                d.simd.vd,
                d.simd.vm,
                d.simd.size,
                d.simd.q,
                d.simd.f,
                d.simd.u_flag,
                d.simd.register_size,
            )
        }
        OpCode32Simd::SimdShImm(d)
        | OpCode32Simd::SimdShImmLong(d)
        | OpCode32Simd::SimdShImmNarrow(d) => {
            A32SimdOp::new(d.vd, d.vm, d.size, d.q, d.f, d.u_flag, d.register_size)
        }
        OpCode32Simd::SimdExt(d) => {
            let s = &d.simd_reg.simd;
            A32SimdOp::new(s.vd, s.vm, s.size, s.q, s.f, s.u_flag, s.register_size)
        }
        OpCode32Simd::SimdRegElem(d) | OpCode32Simd::SimdRegElemLong(d) => {
            let s = &d.simd_reg.simd;
            A32SimdOp::new(s.vd, s.vm, s.size, s.q, s.f, s.u_flag, s.register_size)
        }
        OpCode32Simd::SimdRegLong(d) => {
            let s = &d.simd_reg.simd;
            A32SimdOp::new(s.vd, s.vm, s.size, s.q, s.f, s.u_flag, s.register_size)
        }
        OpCode32Simd::SimdImm(d) => {
            A32SimdOp::new(d.vd, 0, d.size, d.q, false, false, d.register_size)
        }
        OpCode32Simd::SimdLong(d) => {
            A32SimdOp::new(d.vd, d.vm, d.size, false, false, d.u_flag, d.register_size)
        }
        OpCode32Simd::SimdRev(d) => {
            A32SimdOp::new(d.vd, d.vm, d.size, d.q, false, false, d.register_size)
        }
        OpCode32Simd::SimdCvtFFixed(d) => A32SimdOp::new(
            d.simd.vd,
            d.simd.vm,
            d.simd.size,
            d.simd.q,
            d.simd.f,
            d.simd.u_flag,
            d.simd.register_size,
        ),
        OpCode32Simd::SimdS(d) => {
            A32SimdOp::new(d.vd, d.vm, d.size, false, true, false, d.register_size)
        }
        OpCode32Simd::SimdRegS(d) => {
            let s = &d.simd_s;
            A32SimdOp::new(s.vd, s.vm, s.size, false, true, false, s.register_size)
        }
        OpCode32Simd::SimdCvtFI(d) => {
            let s = &d.simd_s;
            A32SimdOp::new(s.vd, s.vm, s.size, false, true, false, s.register_size)
        }
        OpCode32Simd::SimdSel(d) => {
            let s = &d.simd_reg_s.simd_s;
            A32SimdOp::new(s.vd, s.vm, s.size, false, true, false, s.register_size)
        }
        _ => panic!("unexpected A32 SIMD opcode variant for read_a32_simd"),
    }
}

/// Read A32 SIMD register fields (base + vn) from the current opcode.
pub(crate) fn read_a32_simd_reg(ctx: &ArmEmitterContext) -> A32SimdRegOp {
    let curr = ctx.curr_op.expect("no current opcode");
    let op = curr.as_a32_simd();
    match op {
        OpCode32Simd::SimdReg(d) | OpCode32Simd::SimdBinary(d) | OpCode32Simd::SimdRegWide(d) => {
            let base = A32SimdOp::new(
                d.simd.vd,
                d.simd.vm,
                d.simd.size,
                d.simd.q,
                d.simd.f,
                d.simd.u_flag,
                d.simd.register_size,
            );
            A32SimdRegOp::new(base, d.vn)
        }
        OpCode32Simd::SimdExt(d) => {
            let s = &d.simd_reg.simd;
            let base = A32SimdOp::new(s.vd, s.vm, s.size, s.q, s.f, s.u_flag, s.register_size);
            A32SimdRegOp::new(base, d.simd_reg.vn)
        }
        OpCode32Simd::SimdRegElem(d) | OpCode32Simd::SimdRegElemLong(d) => {
            let s = &d.simd_reg.simd;
            let base = A32SimdOp::new(s.vd, s.vm, s.size, s.q, s.f, s.u_flag, s.register_size);
            A32SimdRegOp::new(base, d.simd_reg.vn)
        }
        OpCode32Simd::SimdRegLong(d) => {
            let s = &d.simd_reg.simd;
            let base = A32SimdOp::new(s.vd, s.vm, s.size, s.q, s.f, s.u_flag, s.register_size);
            A32SimdRegOp::new(base, d.simd_reg.vn)
        }
        OpCode32Simd::SimdTbl(d) => {
            let s = &d.simd_reg.simd;
            let base = A32SimdOp::new(s.vd, s.vm, s.size, s.q, s.f, s.u_flag, s.register_size);
            A32SimdRegOp::new(base, d.simd_reg.vn)
        }
        _ => panic!("unexpected A32 SIMD opcode variant for read_a32_simd_reg"),
    }
}

/// Read A32 scalar (SimdS) fields: (vd, vm, size).
pub(crate) fn read_a32_simd_s(ctx: &ArmEmitterContext) -> (u32, u32, u32) {
    let curr = ctx.curr_op.expect("no current opcode");
    let op = curr.as_a32_simd();
    match op {
        OpCode32Simd::SimdS(d) => (d.vd, d.vm, d.size),
        OpCode32Simd::SimdRegS(d) => (d.simd_s.vd, d.simd_s.vm, d.simd_s.size),
        OpCode32Simd::SimdCvtFI(d) => (d.simd_s.vd, d.simd_s.vm, d.simd_s.size),
        OpCode32Simd::SimdSel(d) => (
            d.simd_reg_s.simd_s.vd,
            d.simd_reg_s.simd_s.vm,
            d.simd_reg_s.simd_s.size,
        ),
        _ => panic!("unexpected A32 SIMD opcode variant for read_a32_simd_s"),
    }
}

/// Read A32 scalar register (SimdRegS) fields: (vd, vm, vn, size).
pub(crate) fn read_a32_simd_reg_s(ctx: &ArmEmitterContext) -> (u32, u32, u32, u32) {
    let curr = ctx.curr_op.expect("no current opcode");
    let op = curr.as_a32_simd();
    match op {
        OpCode32Simd::SimdRegS(d) => (d.simd_s.vd, d.simd_s.vm, d.vn, d.simd_s.size),
        OpCode32Simd::SimdSel(d) => (
            d.simd_reg_s.simd_s.vd,
            d.simd_reg_s.simd_s.vm,
            d.simd_reg_s.vn,
            d.simd_reg_s.simd_s.size,
        ),
        _ => panic!("unexpected A32 SIMD opcode variant for read_a32_simd_reg_s"),
    }
}

/// Read A32 SIMD shift-immediate fields.
pub(crate) fn read_a32_simd_sh_imm(ctx: &ArmEmitterContext) -> (A32SimdOp, i32) {
    let curr = ctx.curr_op.expect("no current opcode");
    let op = curr.as_a32_simd();
    match op {
        OpCode32Simd::SimdShImm(d)
        | OpCode32Simd::SimdShImmLong(d)
        | OpCode32Simd::SimdShImmNarrow(d) => {
            let base = A32SimdOp::new(d.vd, d.vm, d.size, d.q, d.f, d.u_flag, d.register_size);
            (base, d.shift)
        }
        _ => panic!("unexpected A32 SIMD opcode variant for read_a32_simd_sh_imm"),
    }
}

/// Read A32 SIMD immediate fields: (vd, qd, q, immediate, size, register_size).
pub(crate) fn read_a32_simd_imm(
    ctx: &ArmEmitterContext,
) -> (u32, i32, bool, i64, u32, RegisterSize) {
    let curr = ctx.curr_op.expect("no current opcode");
    let op = curr.as_a32_simd();
    match op {
        OpCode32Simd::SimdImm(d) => {
            let qd = quadword_index(d.vd, d.register_size);
            (d.vd, qd, d.q, d.immediate, d.size, d.register_size)
        }
        OpCode32Simd::SimdImm44(d) => {
            let qd = quadword_index(d.vd, d.register_size);
            (d.vd, qd, false, d.immediate, d.size, d.register_size)
        }
        _ => panic!("unexpected A32 SIMD opcode variant for read_a32_simd_imm"),
    }
}

// =========================================================================
// A32-specific vector extract (extends to I32, not I64)
// =========================================================================

/// Extract a sign-extended element from an A32 vector register.
pub(crate) fn emit_vector_extract_sx32(
    ctx: &mut ArmEmitterContext,
    reg: i32,
    index: i32,
    size: u32,
) -> OperandId {
    emit_vector_extract_32(ctx, reg, index, size, true)
}

/// Extract a zero-extended element from an A32 vector register.
pub(crate) fn emit_vector_extract_zx32(
    ctx: &mut ArmEmitterContext,
    reg: i32,
    index: i32,
    size: u32,
) -> OperandId {
    emit_vector_extract_32(ctx, reg, index, size, false)
}

/// Extract an element from an A32 vector register.
///
/// Unlike the A64 version, this extends to I32 (not I64) for sizes 0-1.
pub(crate) fn emit_vector_extract_32(
    ctx: &mut ArmEmitterContext,
    reg: i32,
    index: i32,
    size: u32,
    signed: bool,
) -> OperandId {
    let vec = get_vec_a32(ctx, reg);
    let mut res = match size {
        0 => ctx.ctx.vector_extract8(vec, index),
        1 => ctx.ctx.vector_extract16(vec, index),
        2 => ctx.ctx.vector_extract(OperandType::I32, vec, index),
        3 => ctx.ctx.vector_extract(OperandType::I64, vec, index),
        _ => panic!("invalid element size {size}"),
    };

    if signed {
        res = match size {
            0 => ctx.ctx.sign_extend8(OperandType::I32, res),
            1 => ctx.ctx.sign_extend16(OperandType::I32, res),
            _ => res,
        };
    } else {
        res = match size {
            0 => ctx.ctx.zero_extend8(OperandType::I32, res),
            1 => ctx.ctx.zero_extend16(OperandType::I32, res),
            _ => res,
        };
    }

    res
}

// =========================================================================
// Scalar extract / insert
// =========================================================================

/// Extract a scalar from a VFP register.
pub(crate) fn extract_scalar(ctx: &mut ArmEmitterContext, ty: OperandType, reg: u32) -> OperandId {
    if ty == OperandType::FP64 || ty == OperandType::I64 {
        // From dreg.
        let vec = get_vec_a32(ctx, (reg >> 1) as i32);
        ctx.ctx.vector_extract(ty, vec, (reg & 1) as i32)
    } else {
        // From sreg.
        let vec = get_vec_a32(ctx, (reg >> 2) as i32);
        ctx.ctx.vector_extract(ty, vec, (reg & 3) as i32)
    }
}

/// Insert a scalar into a VFP register.
pub(crate) fn insert_scalar(ctx: &mut ArmEmitterContext, reg: u32, value: OperandId) {
    let val_ty = ctx.ctx.operand(value).ty;
    if val_ty == OperandType::FP64 || val_ty == OperandType::I64 {
        // To dreg.
        let vec = get_vec_a32(ctx, (reg >> 1) as i32);
        let insert = ctx.ctx.vector_insert(vec, value, (reg & 1) as i32);
        ctx.ctx.copy_to(vec, insert);
    } else {
        // To sreg.
        let vec = get_vec_a32(ctx, (reg >> 2) as i32);
        let insert = ctx.ctx.vector_insert(vec, value, (reg & 3) as i32);
        ctx.ctx.copy_to(vec, insert);
    }
}

/// Extract a 16-bit scalar from a VFP register.
pub(crate) fn extract_scalar16(ctx: &mut ArmEmitterContext, reg: u32, top: bool) -> OperandId {
    let vec = get_vec_a32(ctx, (reg >> 2) as i32);
    let idx = (((reg & 3) << 1) | u32::from(top)) as i32;
    ctx.ctx.vector_extract16(vec, idx)
}

/// Insert a 16-bit scalar into a VFP register.
pub(crate) fn insert_scalar16(ctx: &mut ArmEmitterContext, reg: u32, top: bool, value: OperandId) {
    let vec = get_vec_a32(ctx, (reg >> 2) as i32);
    let idx = (((reg & 3) << 1) | u32::from(top)) as i32;
    let insert = ctx.ctx.vector_insert16(vec, value, idx);
    ctx.ctx.copy_to(vec, insert);
}

/// Extract a single element from a register using natural element indexing.
pub(crate) fn extract_element(
    ctx: &mut ArmEmitterContext,
    reg: u32,
    size: u32,
    signed: bool,
) -> OperandId {
    emit_vector_extract_32(
        ctx,
        (reg >> (4 - size)) as i32,
        (reg & ((16 >> size) - 1)) as i32,
        size,
        signed,
    )
}

// =========================================================================
// Scalar FP operation helpers
// =========================================================================

/// Emit a scalar unary FP operation using a callback.
pub(crate) fn emit_scalar_unary_op_f32(
    ctx: &mut ArmEmitterContext,
    emit: impl FnOnce(&mut ArmEmitterContext, OperandId) -> OperandId,
) {
    let (vd, vm, size) = read_a32_simd_s(ctx);
    let ty = if (size & 1) != 0 {
        OperandType::FP64
    } else {
        OperandType::FP32
    };
    let m = extract_scalar(ctx, ty, vm);
    let res = emit(ctx, m);
    insert_scalar(ctx, vd, res);
}

/// Emit a scalar binary FP operation using a callback.
pub(crate) fn emit_scalar_binary_op_f32(
    ctx: &mut ArmEmitterContext,
    emit: impl FnOnce(&mut ArmEmitterContext, OperandId, OperandId) -> OperandId,
) {
    let (vd, vm, vn, size) = read_a32_simd_reg_s(ctx);
    let ty = if (size & 1) != 0 {
        OperandType::FP64
    } else {
        OperandType::FP32
    };
    let n = extract_scalar(ctx, ty, vn);
    let m = extract_scalar(ctx, ty, vm);
    let res = emit(ctx, n, m);
    insert_scalar(ctx, vd, res);
}

/// Emit a scalar binary integer operation using a callback.
pub(crate) fn emit_scalar_binary_op_i32(
    ctx: &mut ArmEmitterContext,
    emit: impl FnOnce(&mut ArmEmitterContext, OperandId, OperandId) -> OperandId,
) {
    let (vd, vm, vn, size) = read_a32_simd_reg_s(ctx);
    assert!(
        size >= 2,
        "Cannot perform scalar SIMD on integers < 32 bits"
    );
    let ty = if (size & 1) != 0 {
        OperandType::I64
    } else {
        OperandType::I32
    };
    let n = extract_scalar(ctx, ty, vn);
    let m = extract_scalar(ctx, ty, vm);
    let res = emit(ctx, n, m);
    insert_scalar(ctx, vd, res);
}

/// Emit a scalar ternary FP operation using a callback.
pub(crate) fn emit_scalar_ternary_op_f32(
    ctx: &mut ArmEmitterContext,
    emit: impl FnOnce(&mut ArmEmitterContext, OperandId, OperandId, OperandId) -> OperandId,
) {
    let (vd, vm, vn, size) = read_a32_simd_reg_s(ctx);
    let ty = if (size & 1) != 0 {
        OperandType::FP64
    } else {
        OperandType::FP32
    };
    let a = extract_scalar(ctx, ty, vd);
    let n = extract_scalar(ctx, ty, vn);
    let m = extract_scalar(ctx, ty, vm);
    let res = emit(ctx, a, n, m);
    insert_scalar(ctx, vd, res);
}

// =========================================================================
// Vector FP element-wise operations
// =========================================================================

/// Emit a vector unary FP operation element-by-element.
pub(crate) fn emit_vector_unary_op_f32(
    ctx: &mut ArmEmitterContext,
    emit: impl Fn(&mut ArmEmitterContext, OperandId) -> OperandId,
) {
    let op = read_a32_simd(ctx);
    let size_f = op.size & 1;
    let ty = if size_f != 0 {
        OperandType::FP64
    } else {
        OperandType::FP32
    };
    let elems = op.bytes_count >> (size_f as i32 + 2);

    let mut res = get_vec_a32(ctx, op.qd);

    for index in 0..elems {
        let qm_vec = get_vec_a32(ctx, op.qm);
        let me = ctx.ctx.vector_extract(ty, qm_vec, op.fm + index);
        let val = emit(ctx, me);
        res = ctx.ctx.vector_insert(res, val, op.fd + index);
    }

    let d = get_vec_a32(ctx, op.qd);
    ctx.ctx.copy_to(d, res);
}

/// Emit a vector binary FP operation element-by-element.
pub(crate) fn emit_vector_binary_op_f32(
    ctx: &mut ArmEmitterContext,
    emit: impl Fn(&mut ArmEmitterContext, OperandId, OperandId) -> OperandId,
) {
    let op = read_a32_simd_reg(ctx);
    let size_f = op.base.size & 1;
    let ty = if size_f != 0 {
        OperandType::FP64
    } else {
        OperandType::FP32
    };
    let elems = op.base.bytes_count >> (size_f as i32 + 2);

    let mut res = get_vec_a32(ctx, op.base.qd);

    for index in 0..elems {
        let qn_vec = get_vec_a32(ctx, op.qn);
        let ne = ctx.ctx.vector_extract(ty, qn_vec, op.fn_ + index);
        let qm_vec = get_vec_a32(ctx, op.base.qm);
        let me = ctx.ctx.vector_extract(ty, qm_vec, op.base.fm + index);
        let val = emit(ctx, ne, me);
        res = ctx.ctx.vector_insert(res, val, op.base.fd + index);
    }

    let d = get_vec_a32(ctx, op.base.qd);
    ctx.ctx.copy_to(d, res);
}

/// Emit a vector ternary FP operation element-by-element.
pub(crate) fn emit_vector_ternary_op_f32(
    ctx: &mut ArmEmitterContext,
    emit: impl Fn(&mut ArmEmitterContext, OperandId, OperandId, OperandId) -> OperandId,
) {
    let op = read_a32_simd_reg(ctx);
    let size_f = op.base.size & 1;
    let ty = if size_f != 0 {
        OperandType::FP64
    } else {
        OperandType::FP32
    };
    let elems = op.base.bytes_count >> (size_f as i32 + 2);

    let mut res = get_vec_a32(ctx, op.base.qd);

    for index in 0..elems {
        let qd_vec = get_vec_a32(ctx, op.base.qd);
        let de = ctx.ctx.vector_extract(ty, qd_vec, op.base.fd + index);
        let qn_vec = get_vec_a32(ctx, op.qn);
        let ne = ctx.ctx.vector_extract(ty, qn_vec, op.fn_ + index);
        let qm_vec = get_vec_a32(ctx, op.base.qm);
        let me = ctx.ctx.vector_extract(ty, qm_vec, op.base.fm + index);
        let val = emit(ctx, de, ne, me);
        res = ctx.ctx.vector_insert(res, val, op.base.fd + index);
    }

    let d = get_vec_a32(ctx, op.base.qd);
    ctx.ctx.copy_to(d, res);
}

// =========================================================================
// Vector integer element-wise operations
// =========================================================================

/// Emit a vector unary integer operation with accumulate.
pub(crate) fn emit_vector_unary_accumulate_op_i32(
    ctx: &mut ArmEmitterContext,
    emit: impl Fn(&mut ArmEmitterContext, OperandId) -> OperandId,
    signed: bool,
) {
    let op = read_a32_simd(ctx);
    let elems = op.bytes_count >> op.size as i32;
    let mut res = get_vec_a32(ctx, op.qd);

    for index in 0..elems {
        let de = emit_vector_extract_32(ctx, op.qd, op.id + index, op.size, signed);
        let me = emit_vector_extract_32(ctx, op.qm, op.im + index, op.size, signed);
        let val = emit(ctx, me);
        let sum = ctx.ctx.add(de, val);
        res = emit_vector_insert(ctx, res, sum, (op.id + index) as u32, op.size);
    }

    let d = get_vec_a32(ctx, op.qd);
    ctx.ctx.copy_to(d, res);
}

/// Emit a vector unary integer operation.
pub(crate) fn emit_vector_unary_op_i32(
    ctx: &mut ArmEmitterContext,
    emit: impl Fn(&mut ArmEmitterContext, OperandId) -> OperandId,
    signed: bool,
) {
    let op = read_a32_simd(ctx);
    let elems = op.bytes_count >> op.size as i32;
    let mut res = get_vec_a32(ctx, op.qd);

    for index in 0..elems {
        let me = emit_vector_extract_32(ctx, op.qm, op.im + index, op.size, signed);
        let val = emit(ctx, me);
        res = emit_vector_insert(ctx, res, val, (op.id + index) as u32, op.size);
    }

    let d = get_vec_a32(ctx, op.qd);
    ctx.ctx.copy_to(d, res);
}

/// Emit a vector binary integer operation.
pub(crate) fn emit_vector_binary_op_i32(
    ctx: &mut ArmEmitterContext,
    emit: impl Fn(&mut ArmEmitterContext, OperandId, OperandId) -> OperandId,
    signed: bool,
) {
    let op = read_a32_simd_reg(ctx);
    let elems = op.base.bytes_count >> op.base.size as i32;
    let mut res = get_vec_a32(ctx, op.base.qd);

    for index in 0..elems {
        let ne = emit_vector_extract_32(ctx, op.qn, op.in_ + index, op.base.size, signed);
        let me = emit_vector_extract_32(ctx, op.base.qm, op.base.im + index, op.base.size, signed);
        let val = emit(ctx, ne, me);
        res = emit_vector_insert(ctx, res, val, (op.base.id + index) as u32, op.base.size);
    }

    let d = get_vec_a32(ctx, op.base.qd);
    ctx.ctx.copy_to(d, res);
}

/// Emit a vector binary long integer operation (widens result by one size).
pub(crate) fn emit_vector_binary_long_op_i32(
    ctx: &mut ArmEmitterContext,
    emit: impl Fn(&mut ArmEmitterContext, OperandId, OperandId) -> OperandId,
    signed: bool,
) {
    let op = read_a32_simd_reg(ctx);
    let elems = op.base.bytes_count >> op.base.size as i32;
    let mut res = ctx.ctx.vector_zero();

    for index in 0..elems {
        let mut ne = emit_vector_extract_32(ctx, op.qn, op.in_ + index, op.base.size, signed);
        let mut me =
            emit_vector_extract_32(ctx, op.base.qm, op.base.im + index, op.base.size, signed);

        if op.base.size == 2 {
            ne = if signed {
                ctx.ctx.sign_extend32(OperandType::I64, ne)
            } else {
                ctx.ctx.zero_extend32(OperandType::I64, ne)
            };
            me = if signed {
                ctx.ctx.sign_extend32(OperandType::I64, me)
            } else {
                ctx.ctx.zero_extend32(OperandType::I64, me)
            };
        }

        let val = emit(ctx, ne, me);

        res = emit_vector_insert(ctx, res, val, index as u32, op.base.size + 1);
    }

    let d = get_vec_a32(ctx, op.base.qd);
    ctx.ctx.copy_to(d, res);
}

/// Emit a vector binary wide integer operation (Qn is wide, Qm is narrow).
pub(crate) fn emit_vector_binary_wide_op_i32(
    ctx: &mut ArmEmitterContext,
    emit: impl Fn(&mut ArmEmitterContext, OperandId, OperandId) -> OperandId,
    signed: bool,
) {
    let op = read_a32_simd_reg(ctx);
    let elems = op.base.bytes_count >> op.base.size as i32;
    let mut res = ctx.ctx.vector_zero();

    for index in 0..elems {
        let ne = emit_vector_extract_32(ctx, op.qn, op.in_ + index, op.base.size + 1, signed);
        let mut me =
            emit_vector_extract_32(ctx, op.base.qm, op.base.im + index, op.base.size, signed);

        if op.base.size == 2 {
            me = if signed {
                ctx.ctx.sign_extend32(OperandType::I64, me)
            } else {
                ctx.ctx.zero_extend32(OperandType::I64, me)
            };
        }

        let val = emit(ctx, ne, me);

        res = emit_vector_insert(ctx, res, val, index as u32, op.base.size + 1);
    }

    let d = get_vec_a32(ctx, op.base.qd);
    ctx.ctx.copy_to(d, res);
}

/// Emit a vector immediate binary (Qd op Qm) with shift-immediate fields.
pub(crate) fn emit_vector_imm_binary_qd_qm_op_i32(
    ctx: &mut ArmEmitterContext,
    emit: impl Fn(&mut ArmEmitterContext, OperandId, OperandId) -> OperandId,
    signed: bool,
) {
    let (op, _shift) = read_a32_simd_sh_imm(ctx);
    let elems = op.bytes_count >> op.size as i32;
    let mut res = get_vec_a32(ctx, op.qd);

    for index in 0..elems {
        let de = emit_vector_extract_32(ctx, op.qd, op.id + index, op.size, signed);
        let me = emit_vector_extract_32(ctx, op.qm, op.im + index, op.size, signed);
        let val = emit(ctx, de, me);
        res = emit_vector_insert(ctx, res, val, (op.id + index) as u32, op.size);
    }

    let d = get_vec_a32(ctx, op.qd);
    ctx.ctx.copy_to(d, res);
}

/// Emit a vector immediate binary with zero-extend.
pub(crate) fn emit_vector_imm_binary_qd_qm_op_zx32(
    ctx: &mut ArmEmitterContext,
    emit: impl Fn(&mut ArmEmitterContext, OperandId, OperandId) -> OperandId,
) {
    emit_vector_imm_binary_qd_qm_op_i32(ctx, emit, false);
}

/// Emit a vector immediate binary with sign-extend.
pub(crate) fn emit_vector_imm_binary_qd_qm_op_sx32(
    ctx: &mut ArmEmitterContext,
    emit: impl Fn(&mut ArmEmitterContext, OperandId, OperandId) -> OperandId,
) {
    emit_vector_imm_binary_qd_qm_op_i32(ctx, emit, true);
}

/// Emit a vector ternary long integer operation.
pub(crate) fn emit_vector_ternary_long_op_i32(
    ctx: &mut ArmEmitterContext,
    emit: impl Fn(&mut ArmEmitterContext, OperandId, OperandId, OperandId) -> OperandId,
    signed: bool,
) {
    let op = read_a32_simd_reg(ctx);
    let elems = op.base.bytes_count >> op.base.size as i32;
    let mut res = ctx.ctx.vector_zero();

    for index in 0..elems {
        let de = emit_vector_extract_32(
            ctx,
            op.base.qd,
            op.base.id + index,
            op.base.size + 1,
            signed,
        );
        let mut ne = emit_vector_extract_32(ctx, op.qn, op.in_ + index, op.base.size, signed);
        let mut me =
            emit_vector_extract_32(ctx, op.base.qm, op.base.im + index, op.base.size, signed);

        if op.base.size == 2 {
            ne = if signed {
                ctx.ctx.sign_extend32(OperandType::I64, ne)
            } else {
                ctx.ctx.zero_extend32(OperandType::I64, ne)
            };
            me = if signed {
                ctx.ctx.sign_extend32(OperandType::I64, me)
            } else {
                ctx.ctx.zero_extend32(OperandType::I64, me)
            };
        }

        let val = emit(ctx, de, ne, me);

        res = emit_vector_insert(ctx, res, val, index as u32, op.base.size + 1);
    }

    let d = get_vec_a32(ctx, op.base.qd);
    ctx.ctx.copy_to(d, res);
}

/// Emit a vector ternary integer operation.
pub(crate) fn emit_vector_ternary_op_i32(
    ctx: &mut ArmEmitterContext,
    emit: impl Fn(&mut ArmEmitterContext, OperandId, OperandId, OperandId) -> OperandId,
    signed: bool,
) {
    let op = read_a32_simd_reg(ctx);
    let elems = op.base.bytes_count >> op.base.size as i32;
    let mut res = get_vec_a32(ctx, op.base.qd);

    for index in 0..elems {
        let de = emit_vector_extract_32(ctx, op.base.qd, op.base.id + index, op.base.size, signed);
        let ne = emit_vector_extract_32(ctx, op.qn, op.in_ + index, op.base.size, signed);
        let me = emit_vector_extract_32(ctx, op.base.qm, op.base.im + index, op.base.size, signed);
        let val = emit(ctx, de, ne, me);
        res = emit_vector_insert(ctx, res, val, (op.base.id + index) as u32, op.base.size);
    }

    let d = get_vec_a32(ctx, op.base.qd);
    ctx.ctx.copy_to(d, res);
}

// Signed/unsigned convenience wrappers

pub(crate) fn emit_vector_unary_op_sx32(
    ctx: &mut ArmEmitterContext,
    emit: impl Fn(&mut ArmEmitterContext, OperandId) -> OperandId,
) {
    emit_vector_unary_op_i32(ctx, emit, true);
}

pub(crate) fn emit_vector_unary_op_sx32_accum(
    ctx: &mut ArmEmitterContext,
    emit: impl Fn(&mut ArmEmitterContext, OperandId) -> OperandId,
    accumulate: bool,
) {
    if accumulate {
        emit_vector_unary_accumulate_op_i32(ctx, emit, true);
    } else {
        emit_vector_unary_op_i32(ctx, emit, true);
    }
}

pub(crate) fn emit_vector_binary_op_sx32(
    ctx: &mut ArmEmitterContext,
    emit: impl Fn(&mut ArmEmitterContext, OperandId, OperandId) -> OperandId,
) {
    emit_vector_binary_op_i32(ctx, emit, true);
}

pub(crate) fn emit_vector_ternary_op_sx32(
    ctx: &mut ArmEmitterContext,
    emit: impl Fn(&mut ArmEmitterContext, OperandId, OperandId, OperandId) -> OperandId,
) {
    emit_vector_ternary_op_i32(ctx, emit, true);
}

pub(crate) fn emit_vector_unary_op_zx32(
    ctx: &mut ArmEmitterContext,
    emit: impl Fn(&mut ArmEmitterContext, OperandId) -> OperandId,
) {
    emit_vector_unary_op_i32(ctx, emit, false);
}

pub(crate) fn emit_vector_unary_op_zx32_accum(
    ctx: &mut ArmEmitterContext,
    emit: impl Fn(&mut ArmEmitterContext, OperandId) -> OperandId,
    accumulate: bool,
) {
    if accumulate {
        emit_vector_unary_accumulate_op_i32(ctx, emit, false);
    } else {
        emit_vector_unary_op_i32(ctx, emit, false);
    }
}

pub(crate) fn emit_vector_binary_op_zx32(
    ctx: &mut ArmEmitterContext,
    emit: impl Fn(&mut ArmEmitterContext, OperandId, OperandId) -> OperandId,
) {
    emit_vector_binary_op_i32(ctx, emit, false);
}

pub(crate) fn emit_vector_ternary_op_zx32(
    ctx: &mut ArmEmitterContext,
    emit: impl Fn(&mut ArmEmitterContext, OperandId, OperandId, OperandId) -> OperandId,
) {
    emit_vector_ternary_op_i32(ctx, emit, false);
}

// =========================================================================
// Vector by-scalar operations
// =========================================================================

/// Emit a vector-by-scalar FP operation.
pub(crate) fn emit_vector_by_scalar_op_f32(
    ctx: &mut ArmEmitterContext,
    emit: impl Fn(&mut ArmEmitterContext, OperandId, OperandId) -> OperandId,
) {
    let op = read_a32_simd_reg(ctx);
    let size_f = op.base.size & 1;
    let ty = if size_f != 0 {
        OperandType::FP64
    } else {
        OperandType::FP32
    };
    let elems = op.base.bytes_count >> (size_f as i32 + 2);

    let m = extract_scalar(ctx, ty, op.base.vm);
    let mut res = get_vec_a32(ctx, op.base.qd);

    for index in 0..elems {
        let qn_vec = get_vec_a32(ctx, op.qn);
        let ne = ctx.ctx.vector_extract(ty, qn_vec, op.fn_ + index);
        let val = emit(ctx, ne, m);
        res = ctx.ctx.vector_insert(res, val, op.base.fd + index);
    }

    let d = get_vec_a32(ctx, op.base.qd);
    ctx.ctx.copy_to(d, res);
}

/// Emit a vector-by-scalar integer operation.
pub(crate) fn emit_vector_by_scalar_op_i32(
    ctx: &mut ArmEmitterContext,
    emit: impl Fn(&mut ArmEmitterContext, OperandId, OperandId) -> OperandId,
    signed: bool,
) {
    let op = read_a32_simd_reg(ctx);
    let m = extract_element(ctx, op.base.vm, op.base.size, signed);
    let elems = op.base.bytes_count >> op.base.size as i32;
    let mut res = get_vec_a32(ctx, op.base.qd);

    for index in 0..elems {
        let ne = emit_vector_extract_32(ctx, op.qn, op.in_ + index, op.base.size, signed);
        let val = emit(ctx, ne, m);
        res = emit_vector_insert(ctx, res, val, (op.base.id + index) as u32, op.base.size);
    }

    let d = get_vec_a32(ctx, op.base.qd);
    ctx.ctx.copy_to(d, res);
}

/// Emit a vector-by-scalar long integer operation.
pub(crate) fn emit_vector_by_scalar_long_op_i32(
    ctx: &mut ArmEmitterContext,
    emit: impl Fn(&mut ArmEmitterContext, OperandId, OperandId) -> OperandId,
    signed: bool,
) {
    let op = read_a32_simd_reg(ctx);
    let mut m = extract_element(ctx, op.base.vm, op.base.size, signed);

    if op.base.size == 2 {
        m = if signed {
            ctx.ctx.sign_extend32(OperandType::I64, m)
        } else {
            ctx.ctx.zero_extend32(OperandType::I64, m)
        };
    }

    let elems = op.base.bytes_count >> op.base.size as i32;
    let mut res = ctx.ctx.vector_zero();

    for index in 0..elems {
        let mut ne = emit_vector_extract_32(ctx, op.qn, op.in_ + index, op.base.size, signed);
        if op.base.size == 2 {
            ne = if signed {
                ctx.ctx.sign_extend32(OperandType::I64, ne)
            } else {
                ctx.ctx.zero_extend32(OperandType::I64, ne)
            };
        }
        let val = emit(ctx, ne, m);
        res = emit_vector_insert(ctx, res, val, index as u32, op.base.size + 1);
    }

    let d = get_vec_a32(ctx, op.base.qd);
    ctx.ctx.copy_to(d, res);
}

/// Emit a vector-by-scalar FP ternary operation (d, n, scalar_m).
pub(crate) fn emit_vectors_by_scalar_op_f32(
    ctx: &mut ArmEmitterContext,
    emit: impl Fn(&mut ArmEmitterContext, OperandId, OperandId, OperandId) -> OperandId,
) {
    let op = read_a32_simd_reg(ctx);
    let size_f = op.base.size & 1;
    let ty = if size_f != 0 {
        OperandType::FP64
    } else {
        OperandType::FP32
    };
    let elems = op.base.bytes_count >> (size_f as i32 + 2);

    let m = extract_scalar(ctx, ty, op.base.vm);
    let mut res = get_vec_a32(ctx, op.base.qd);

    for index in 0..elems {
        let qd_vec = get_vec_a32(ctx, op.base.qd);
        let de = ctx.ctx.vector_extract(ty, qd_vec, op.base.fd + index);
        let qn_vec = get_vec_a32(ctx, op.qn);
        let ne = ctx.ctx.vector_extract(ty, qn_vec, op.fn_ + index);
        let val = emit(ctx, de, ne, m);
        res = ctx.ctx.vector_insert(res, val, op.base.fd + index);
    }

    let d = get_vec_a32(ctx, op.base.qd);
    ctx.ctx.copy_to(d, res);
}

/// Emit a vector-by-scalar integer ternary operation (d, n, scalar_m).
pub(crate) fn emit_vectors_by_scalar_op_i32(
    ctx: &mut ArmEmitterContext,
    emit: impl Fn(&mut ArmEmitterContext, OperandId, OperandId, OperandId) -> OperandId,
    signed: bool,
) {
    let op = read_a32_simd_reg(ctx);
    let vm = op.base.vm;
    let size = op.base.size;
    let m = emit_vector_extract_32(
        ctx,
        (vm >> (4 - size)) as i32,
        (vm & ((1 << (4 - size)) - 1)) as i32,
        size,
        signed,
    );
    let elems = op.base.bytes_count >> size as i32;
    let mut res = get_vec_a32(ctx, op.base.qd);

    for index in 0..elems {
        let de = emit_vector_extract_32(ctx, op.base.qd, op.base.id + index, size, signed);
        let ne = emit_vector_extract_32(ctx, op.qn, op.in_ + index, size, signed);
        let val = emit(ctx, de, ne, m);
        res = emit_vector_insert(ctx, res, val, (op.base.id + index) as u32, size);
    }

    let d = get_vec_a32(ctx, op.base.qd);
    ctx.ctx.copy_to(d, res);
}

// =========================================================================
// Pairwise operations
// =========================================================================

/// Emit a vector pairwise FP operation.
pub(crate) fn emit_vector_pairwise_op_f32(
    ctx: &mut ArmEmitterContext,
    emit: impl Fn(&mut ArmEmitterContext, OperandId, OperandId) -> OperandId,
) {
    let op = read_a32_simd_reg(ctx);
    let size_f = op.base.size & 1;
    let ty = if size_f != 0 {
        OperandType::FP64
    } else {
        OperandType::FP32
    };
    let elems = op.base.bytes_count >> (size_f as i32 + 2);
    let pairs = elems >> 1;

    let mut res = get_vec_a32(ctx, op.base.qd);

    for index in 0..pairs {
        let pair_index = index << 1;

        let nvec = get_vec_a32(ctx, op.qn);
        let n1 = ctx.ctx.vector_extract(ty, nvec, op.fn_ + pair_index);
        let nvec = get_vec_a32(ctx, op.qn);
        let n2 = ctx.ctx.vector_extract(ty, nvec, op.fn_ + pair_index + 1);
        let val = emit(ctx, n1, n2);
        res = ctx.ctx.vector_insert(res, val, op.base.fd + index);

        let mvec = get_vec_a32(ctx, op.base.qm);
        let m1 = ctx.ctx.vector_extract(ty, mvec, op.base.fm + pair_index);
        let mvec = get_vec_a32(ctx, op.base.qm);
        let m2 = ctx
            .ctx
            .vector_extract(ty, mvec, op.base.fm + pair_index + 1);
        let val = emit(ctx, m1, m2);
        res = ctx.ctx.vector_insert(res, val, op.base.fd + index + pairs);
    }

    let d = get_vec_a32(ctx, op.base.qd);
    ctx.ctx.copy_to(d, res);
}

/// Emit a vector pairwise integer operation.
pub(crate) fn emit_vector_pairwise_op_i32(
    ctx: &mut ArmEmitterContext,
    emit: impl Fn(&mut ArmEmitterContext, OperandId, OperandId) -> OperandId,
    signed: bool,
) {
    let op = read_a32_simd_reg(ctx);
    let elems = op.base.bytes_count >> op.base.size as i32;
    let pairs = elems >> 1;

    let mut res = get_vec_a32(ctx, op.base.qd);

    for index in 0..pairs {
        let pair_index = index << 1;
        let n1 = emit_vector_extract_32(ctx, op.qn, op.in_ + pair_index, op.base.size, signed);
        let n2 = emit_vector_extract_32(ctx, op.qn, op.in_ + pair_index + 1, op.base.size, signed);
        let m1 = emit_vector_extract_32(
            ctx,
            op.base.qm,
            op.base.im + pair_index,
            op.base.size,
            signed,
        );
        let m2 = emit_vector_extract_32(
            ctx,
            op.base.qm,
            op.base.im + pair_index + 1,
            op.base.size,
            signed,
        );

        let val = emit(ctx, n1, n2);
        res = emit_vector_insert(ctx, res, val, (op.base.id + index) as u32, op.base.size);
        let val = emit(ctx, m1, m2);
        res = emit_vector_insert(
            ctx,
            res,
            val,
            (op.base.id + index + pairs) as u32,
            op.base.size,
        );
    }

    let d = get_vec_a32(ctx, op.base.qd);
    ctx.ctx.copy_to(d, res);
}

/// Emit a vector pairwise long integer operation.
pub(crate) fn emit_vector_pairwise_long_op_i32(
    ctx: &mut ArmEmitterContext,
    emit: impl Fn(&mut ArmEmitterContext, OperandId, OperandId) -> OperandId,
    signed: bool,
) {
    let op = read_a32_simd(ctx);
    let elems = (if op.q { 16 } else { 8 }) >> op.size as i32;
    let pairs = elems >> 1;
    let id = ((op.vd & 1) as i32) * pairs;

    let mut res = get_vec_a32(ctx, op.qd);

    for index in 0..pairs {
        let pair_index = index << 1;
        let mut m1 = emit_vector_extract_32(ctx, op.qm, op.im + pair_index, op.size, signed);
        let mut m2 = emit_vector_extract_32(ctx, op.qm, op.im + pair_index + 1, op.size, signed);

        if op.size == 2 {
            m1 = if signed {
                ctx.ctx.sign_extend32(OperandType::I64, m1)
            } else {
                ctx.ctx.zero_extend32(OperandType::I64, m1)
            };
            m2 = if signed {
                ctx.ctx.sign_extend32(OperandType::I64, m2)
            } else {
                ctx.ctx.zero_extend32(OperandType::I64, m2)
            };
        }

        let val = emit(ctx, m1, m2);
        res = emit_vector_insert(ctx, res, val, (id + index) as u32, op.size + 1);
    }

    let d = get_vec_a32(ctx, op.qd);
    ctx.ctx.copy_to(d, res);
}

/// Emit a vector pairwise ternary long integer operation.
pub(crate) fn emit_vector_pairwise_ternary_long_op_i32(
    ctx: &mut ArmEmitterContext,
    emit: impl Fn(&mut ArmEmitterContext, OperandId, OperandId, OperandId) -> OperandId,
    signed: bool,
) {
    let op = read_a32_simd(ctx);
    let elems = op.bytes_count >> op.size as i32;
    let pairs = elems >> 1;

    let mut res = get_vec_a32(ctx, op.qd);

    for index in 0..pairs {
        let pair_index = index * 2;
        let mut m1 = emit_vector_extract_32(ctx, op.qm, op.im + pair_index, op.size, signed);
        let mut m2 = emit_vector_extract_32(ctx, op.qm, op.im + pair_index + 1, op.size, signed);

        if op.size == 2 {
            m1 = if signed {
                ctx.ctx.sign_extend32(OperandType::I64, m1)
            } else {
                ctx.ctx.zero_extend32(OperandType::I64, m1)
            };
            m2 = if signed {
                ctx.ctx.sign_extend32(OperandType::I64, m2)
            } else {
                ctx.ctx.zero_extend32(OperandType::I64, m2)
            };
        }

        let dst_idx = (op.id >> 1) + index;
        let d1 = emit_vector_extract_32(ctx, op.qd, dst_idx, op.size + 1, signed);
        let val = emit(ctx, m1, m2, d1);
        res = emit_vector_insert(ctx, res, val, dst_idx as u32, op.size + 1);
    }

    let d = get_vec_a32(ctx, op.qd);
    ctx.ctx.copy_to(d, res);
}

// =========================================================================
// Narrow operations
// =========================================================================

/// Emit a vector unary narrow operation (result is one size narrower).
pub(crate) fn emit_vector_unary_narrow_op32(
    ctx: &mut ArmEmitterContext,
    emit: impl Fn(&mut ArmEmitterContext, OperandId) -> OperandId,
    signed: bool,
) {
    let op = read_a32_simd(ctx);
    let elems = 8i32 >> op.size as i32;
    let mut res = get_vec_a32(ctx, op.qd);
    let id = ((op.vd & 1) as i32) << (3u32.wrapping_sub(op.size) as i32);

    for index in 0..elems {
        let m = emit_vector_extract_32(ctx, op.qm, index, op.size + 1, signed);
        let val = emit(ctx, m);
        res = emit_vector_insert(ctx, res, val, (id + index) as u32, op.size);
    }

    let d = get_vec_a32(ctx, op.qd);
    ctx.ctx.copy_to(d, res);
}

// =========================================================================
// Immediate unary operation
// =========================================================================

/// Emit a vector immediate unary operation.
pub(crate) fn emit_vector_imm_unary_op32(
    ctx: &mut ArmEmitterContext,
    emit: impl Fn(&mut ArmEmitterContext, OperandId) -> OperandId,
) {
    let (vd, _qd, _q, immediate, size, register_size) = read_a32_simd_imm(ctx);
    let imm = ctx.ctx.const_i64(immediate);

    let (qi, sub) = get_quadword_and_subindex(vd, register_size);
    let elems_per_side = bytes_count(register_size) >> size as i32;
    let total_elems = elems_per_side;

    let mut res = get_vec_a32(ctx, qi);

    for item in 0..total_elems {
        let idx = item + sub * elems_per_side;
        let val = emit(ctx, imm);
        res = emit_vector_insert(ctx, res, val, idx as u32, size);
    }

    let d = get_vec_a32(ctx, qi);
    ctx.ctx.copy_to(d, res);
}

// =========================================================================
// Doubleword move / insert helpers (for SSE intrinsic paths)
// =========================================================================

/// Move a doubleword within a V128 register between the low and high halves.
pub(crate) fn emit_move_double_word_to_side(
    ctx: &mut ArmEmitterContext,
    input: OperandId,
    original_v: u32,
    target_v: u32,
) -> OperandId {
    let original_side = original_v & 1;
    let target_side = target_v & 1;

    if original_side == target_side {
        return input;
    }

    if target_side == 1 {
        // Low to high.
        ctx.ctx
            .add_intrinsic(Intrinsic::X86_MOVLHPS, &[input, input])
    } else {
        // High to low.
        ctx.ctx
            .add_intrinsic(Intrinsic::X86_MOVHLPS, &[input, input])
    }
}

/// Insert a doubleword from `value` into `target` at the given side.
pub(crate) fn emit_double_word_insert(
    ctx: &mut ArmEmitterContext,
    target: OperandId,
    value: OperandId,
    target_v: u32,
) -> OperandId {
    let target_side = target_v & 1;
    let shuffle_mask = ctx.ctx.const_i32(2);

    if target_side == 1 {
        ctx.ctx
            .add_intrinsic(Intrinsic::X86_SHUFPD, &[target, value, shuffle_mask])
    } else {
        ctx.ctx
            .add_intrinsic(Intrinsic::X86_SHUFPD, &[value, target, shuffle_mask])
    }
}

/// Insert a scalar (at index 0 of `value`) into `target` at the given register index.
pub(crate) fn emit_scalar_insert(
    ctx: &mut ArmEmitterContext,
    target: OperandId,
    value: OperandId,
    reg: u32,
    double_width: bool,
) -> OperandId {
    let index = reg & if double_width { 1 } else { 3 };

    if double_width {
        if index == 1 {
            ctx.ctx
                .add_intrinsic(Intrinsic::X86_MOVLHPS, &[target, value])
        } else {
            let two = ctx.ctx.const_i32(2);
            ctx.ctx
                .add_intrinsic(Intrinsic::X86_SHUFPD, &[value, target, two])
        }
    } else {
        // Host intrinsic emitted directly; the C# runtime CPU-feature / FastFP gate is unnecessary on this port's target host.
        let mask = ctx.ctx.const_i32((index << 4) as i32);
        ctx.ctx
            .add_intrinsic(Intrinsic::X86_INSERTPS, &[target, value, mask])
    }
}

/// Swap a scalar element to/from index 0 within a V128 register.
pub(crate) fn emit_swap_scalar(
    ctx: &mut ArmEmitterContext,
    target: OperandId,
    reg: u32,
    double_width: bool,
) -> OperandId {
    let index = reg & if double_width { 1 } else { 3 };

    if index == 0 {
        return target;
    }

    if double_width {
        let mask = ctx.ctx.const_i32(1); // Swap top and bottom
        ctx.ctx
            .add_intrinsic(Intrinsic::X86_SHUFPD, &[target, target, mask])
    } else {
        let mut shuffle_mask = (3 << 6) | (2 << 4) | (1 << 2) | index;
        shuffle_mask &= !(3 << (index * 2));
        let mask = ctx.ctx.const_i32(shuffle_mask as i32);
        ctx.ctx
            .add_intrinsic(Intrinsic::X86_SHUFPS, &[target, target, mask])
    }
}

// =========================================================================
// SIMD whole-register intrinsic operations
// =========================================================================

/// Emit a vector unary operation using a SIMD intrinsic (whole-register).
pub(crate) fn emit_vector_unary_op_simd32(
    ctx: &mut ArmEmitterContext,
    vector_func: impl FnOnce(&mut ArmEmitterContext, OperandId) -> OperandId,
) {
    let op = read_a32_simd(ctx);
    let mut m = get_vec_a32(ctx, op.qm);
    let d = get_vec_a32(ctx, op.qd);

    if !op.q {
        m = emit_move_double_word_to_side(ctx, m, op.vm, op.vd);
    }

    let mut res = vector_func(ctx, m);

    if !op.q {
        res = emit_double_word_insert(ctx, d, res, op.vd);
    }

    let d = get_vec_a32(ctx, op.qd);
    ctx.ctx.copy_to(d, res);
}

/// Emit a vector unary FP operation using intrinsics.
pub(crate) fn emit_vector_unary_op_f32_intrinsic(
    ctx: &mut ArmEmitterContext,
    inst32: Intrinsic,
    inst64: Intrinsic,
) {
    let op = read_a32_simd(ctx);
    let inst = if (op.size & 1) != 0 { inst64 } else { inst32 };
    emit_vector_unary_op_simd32(ctx, |ctx, m| ctx.ctx.add_intrinsic(inst, &[m]));
}

/// Emit a vector binary operation using a SIMD intrinsic (whole-register).
pub(crate) fn emit_vector_binary_op_simd32(
    ctx: &mut ArmEmitterContext,
    vector_func: impl FnOnce(&mut ArmEmitterContext, OperandId, OperandId) -> OperandId,
    side: i32,
) {
    let op = read_a32_simd_reg(ctx);
    let mut n = get_vec_a32(ctx, op.qn);
    let mut m = get_vec_a32(ctx, op.base.qm);
    let d = get_vec_a32(ctx, op.base.qd);

    let side = if side == -1 { op.base.vd } else { side as u32 };

    if !op.base.q {
        n = emit_move_double_word_to_side(ctx, n, op.vn, side);
        m = emit_move_double_word_to_side(ctx, m, op.base.vm, side);
    }

    let mut res = vector_func(ctx, n, m);

    if !op.base.q {
        if side != op.base.vd {
            res = emit_move_double_word_to_side(ctx, res, side, op.base.vd);
        }
        res = emit_double_word_insert(ctx, d, res, op.base.vd);
    }

    let d = get_vec_a32(ctx, op.base.qd);
    ctx.ctx.copy_to(d, res);
}

/// Emit a vector binary FP operation using intrinsics.
pub(crate) fn emit_vector_binary_op_f32_intrinsic(
    ctx: &mut ArmEmitterContext,
    inst32: Intrinsic,
    inst64: Intrinsic,
) {
    let op = read_a32_simd_reg(ctx);
    let inst = if (op.base.size & 1) != 0 {
        inst64
    } else {
        inst32
    };
    emit_vector_binary_op_simd32(ctx, |ctx, n, m| ctx.ctx.add_intrinsic(inst, &[n, m]), -1);
}

/// Emit a vector ternary operation using a SIMD intrinsic (whole-register).
pub(crate) fn emit_vector_ternary_op_simd32(
    ctx: &mut ArmEmitterContext,
    vector_func: impl FnOnce(&mut ArmEmitterContext, OperandId, OperandId, OperandId) -> OperandId,
) {
    let op = read_a32_simd_reg(ctx);
    let mut n = get_vec_a32(ctx, op.qn);
    let mut m = get_vec_a32(ctx, op.base.qm);
    let d = get_vec_a32(ctx, op.base.qd);
    let initial_d = d;

    if !op.base.q {
        n = emit_move_double_word_to_side(ctx, n, op.vn, op.base.vd);
        m = emit_move_double_word_to_side(ctx, m, op.base.vm, op.base.vd);
    }

    let mut res = vector_func(ctx, d, n, m);

    if !op.base.q {
        res = emit_double_word_insert(ctx, initial_d, res, op.base.vd);
    }

    // Note: copy_to initial_d (same register reference as d)
    ctx.ctx.copy_to(initial_d, res);
}

/// Emit a vector ternary FP operation using two intrinsics.
pub(crate) fn emit_vector_ternary_op_f32_intrinsic(
    ctx: &mut ArmEmitterContext,
    inst32pt1: Intrinsic,
    inst64pt1: Intrinsic,
    inst32pt2: Intrinsic,
    inst64pt2: Intrinsic,
) {
    let op = read_a32_simd_reg(ctx);
    let inst1 = if (op.base.size & 1) != 0 {
        inst64pt1
    } else {
        inst32pt1
    };
    let inst2 = if (op.base.size & 1) != 0 {
        inst64pt2
    } else {
        inst32pt2
    };

    emit_vector_ternary_op_simd32(ctx, |ctx, d, n, m| {
        let tmp = ctx.ctx.add_intrinsic(inst1, &[n, m]);
        ctx.ctx.add_intrinsic(inst2, &[d, tmp])
    });
}

/// Emit a vector ternary FP operation with a single 32-bit intrinsic.
pub(crate) fn emit_vector_ternary_op_f32_single_intrinsic(
    ctx: &mut ArmEmitterContext,
    inst32: Intrinsic,
) {
    emit_vector_ternary_op_simd32(ctx, |ctx, d, n, m| {
        ctx.ctx.add_intrinsic(inst32, &[d, n, m])
    });
}

// =========================================================================
// Scalar SIMD intrinsic operations
// =========================================================================

/// Emit a scalar unary operation using a SIMD intrinsic.
pub(crate) fn emit_scalar_unary_op_simd32(
    ctx: &mut ArmEmitterContext,
    scalar_func: impl FnOnce(&mut ArmEmitterContext, OperandId) -> OperandId,
) {
    let (vd, vm, size) = read_a32_simd_s(ctx);
    let double_size = (size & 1) != 0;
    let shift = if double_size { 1 } else { 2 };
    let mut m = get_vec_a32(ctx, (vm >> shift) as i32);
    let d = get_vec_a32(ctx, (vd >> shift) as i32);

    m = emit_swap_scalar(ctx, m, vm, double_size);
    let res = scalar_func(ctx, m);
    let res = emit_scalar_insert(ctx, d, res, vd, double_size);

    let d = get_vec_a32(ctx, (vd >> shift) as i32);
    ctx.ctx.copy_to(d, res);
}

/// Emit a scalar unary FP operation using intrinsics.
pub(crate) fn emit_scalar_unary_op_f32_intrinsic(
    ctx: &mut ArmEmitterContext,
    inst32: Intrinsic,
    inst64: Intrinsic,
) {
    let (_, _, size) = read_a32_simd_s(ctx);
    let inst = if (size & 1) != 0 { inst64 } else { inst32 };
    emit_scalar_unary_op_simd32(ctx, |ctx, m| ctx.ctx.add_intrinsic(inst, &[m]));
}

/// Emit a scalar binary operation using a SIMD intrinsic.
pub(crate) fn emit_scalar_binary_op_simd32(
    ctx: &mut ArmEmitterContext,
    scalar_func: impl FnOnce(&mut ArmEmitterContext, OperandId, OperandId) -> OperandId,
) {
    let (vd, vm, vn, size) = read_a32_simd_reg_s(ctx);
    let double_size = (size & 1) != 0;
    let shift = if double_size { 1 } else { 2 };
    let mut n = get_vec_a32(ctx, (vn >> shift) as i32);
    let mut m = get_vec_a32(ctx, (vm >> shift) as i32);
    let d = get_vec_a32(ctx, (vd >> shift) as i32);

    n = emit_swap_scalar(ctx, n, vn, double_size);
    m = emit_swap_scalar(ctx, m, vm, double_size);
    let res = scalar_func(ctx, n, m);
    let res = emit_scalar_insert(ctx, d, res, vd, double_size);

    let d = get_vec_a32(ctx, (vd >> shift) as i32);
    ctx.ctx.copy_to(d, res);
}

/// Emit a scalar binary FP operation using intrinsics.
pub(crate) fn emit_scalar_binary_op_f32_intrinsic(
    ctx: &mut ArmEmitterContext,
    inst32: Intrinsic,
    inst64: Intrinsic,
) {
    let (_, _, _, size) = read_a32_simd_reg_s(ctx);
    let inst = if (size & 1) != 0 { inst64 } else { inst32 };
    emit_scalar_binary_op_simd32(ctx, |ctx, n, m| ctx.ctx.add_intrinsic(inst, &[n, m]));
}

/// Emit a scalar ternary operation using a SIMD intrinsic.
pub(crate) fn emit_scalar_ternary_op_simd32(
    ctx: &mut ArmEmitterContext,
    scalar_func: impl FnOnce(&mut ArmEmitterContext, OperandId, OperandId, OperandId) -> OperandId,
) {
    let (vd, vm, vn, size) = read_a32_simd_reg_s(ctx);
    let double_size = (size & 1) != 0;
    let shift = if double_size { 1 } else { 2 };
    let mut n = get_vec_a32(ctx, (vn >> shift) as i32);
    let mut m = get_vec_a32(ctx, (vm >> shift) as i32);
    let mut d = get_vec_a32(ctx, (vd >> shift) as i32);
    let initial_d = d;

    n = emit_swap_scalar(ctx, n, vn, double_size);
    m = emit_swap_scalar(ctx, m, vm, double_size);
    d = emit_swap_scalar(ctx, d, vd, double_size);
    let res = scalar_func(ctx, d, n, m);
    let res = emit_scalar_insert(ctx, initial_d, res, vd, double_size);

    let d = get_vec_a32(ctx, (vd >> shift) as i32);
    ctx.ctx.copy_to(d, res);
}

/// Emit a scalar ternary FP operation using intrinsics.
pub(crate) fn emit_scalar_ternary_op_f32_intrinsic(
    ctx: &mut ArmEmitterContext,
    inst32: Intrinsic,
    inst64: Intrinsic,
) {
    let (_, _, _, size) = read_a32_simd_reg_s(ctx);
    let inst = if (size & 1) != 0 { inst64 } else { inst32 };
    emit_scalar_ternary_op_simd32(ctx, |ctx, d, n, m| ctx.ctx.add_intrinsic(inst, &[d, n, m]));
}

/// Emit a scalar ternary FP operation with two intrinsics (multiply-add pattern).
pub(crate) fn emit_scalar_ternary_op_f32_two_intrinsics(
    ctx: &mut ArmEmitterContext,
    inst32pt1: Intrinsic,
    inst64pt1: Intrinsic,
    inst32pt2: Intrinsic,
    inst64pt2: Intrinsic,
    is_neg_d: bool,
) {
    let (_, _, _, size) = read_a32_simd_reg_s(ctx);
    let double_size = (size & 1) != 0;
    let inst1 = if double_size { inst64pt1 } else { inst32pt1 };
    let inst2 = if double_size { inst64pt2 } else { inst32pt2 };

    emit_scalar_ternary_op_simd32(ctx, |ctx, mut d, n, m| {
        let tmp = ctx.ctx.add_intrinsic(inst1, &[n, m]);

        if is_neg_d {
            let mask = if double_size {
                super::inst_emit_simd_helper::x86_get_scalar_f64(ctx, -0.0_f64)
            } else {
                super::inst_emit_simd_helper::x86_get_scalar_f32(ctx, -0.0_f32)
            };
            d = if double_size {
                ctx.ctx.add_intrinsic(Intrinsic::X86_XORPD, &[mask, d])
            } else {
                ctx.ctx.add_intrinsic(Intrinsic::X86_XORPS, &[mask, d])
            };
        }

        ctx.ctx.add_intrinsic(inst2, &[d, tmp])
    });
}

// =========================================================================
// Vector by-scalar SIMD intrinsic operations
// =========================================================================

/// Emit a vector-by-scalar operation using a SIMD intrinsic.
pub(crate) fn emit_vector_by_scalar_op_simd32(
    ctx: &mut ArmEmitterContext,
    vector_func: impl FnOnce(&mut ArmEmitterContext, OperandId, OperandId) -> OperandId,
) {
    let op = read_a32_simd_reg(ctx);
    let mut n = get_vec_a32(ctx, op.qn);
    let d = get_vec_a32(ctx, op.base.qd);

    let index = op.base.vm & 3;
    let dupe_mask = (index << 6) | (index << 4) | (index << 2) | index;
    let mut m = get_vec_a32(ctx, (op.base.vm >> 2) as i32);
    let mask = ctx.ctx.const_i32(dupe_mask as i32);
    m = ctx.ctx.add_intrinsic(Intrinsic::X86_SHUFPS, &[m, m, mask]);

    if !op.base.q {
        n = emit_move_double_word_to_side(ctx, n, op.vn, op.base.vd);
    }

    let mut res = vector_func(ctx, n, m);

    if !op.base.q {
        res = emit_double_word_insert(ctx, d, res, op.base.vd);
    }

    let d = get_vec_a32(ctx, op.base.qd);
    ctx.ctx.copy_to(d, res);
}

/// Emit a vector-by-scalar FP operation using intrinsics.
pub(crate) fn emit_vector_by_scalar_op_f32_intrinsic(
    ctx: &mut ArmEmitterContext,
    inst32: Intrinsic,
    inst64: Intrinsic,
) {
    let op = read_a32_simd_reg(ctx);
    let inst = if (op.base.size & 1) != 0 {
        inst64
    } else {
        inst32
    };
    emit_vector_by_scalar_op_simd32(ctx, |ctx, n, m| ctx.ctx.add_intrinsic(inst, &[n, m]));
}

/// Emit a vector-by-scalar ternary operation using a SIMD intrinsic.
pub(crate) fn emit_vectors_by_scalar_op_simd32(
    ctx: &mut ArmEmitterContext,
    vector_func: impl FnOnce(&mut ArmEmitterContext, OperandId, OperandId, OperandId) -> OperandId,
) {
    let op = read_a32_simd_reg(ctx);
    let mut n = get_vec_a32(ctx, op.qn);
    let d = get_vec_a32(ctx, op.base.qd);
    let initial_d = d;

    let index = op.base.vm & 3;
    let dupe_mask = (index << 6) | (index << 4) | (index << 2) | index;
    let mut m = get_vec_a32(ctx, (op.base.vm >> 2) as i32);
    let mask = ctx.ctx.const_i32(dupe_mask as i32);
    m = ctx.ctx.add_intrinsic(Intrinsic::X86_SHUFPS, &[m, m, mask]);

    if !op.base.q {
        n = emit_move_double_word_to_side(ctx, n, op.vn, op.base.vd);
    }

    let mut res = vector_func(ctx, d, n, m);

    if !op.base.q {
        res = emit_double_word_insert(ctx, initial_d, res, op.base.vd);
    }

    ctx.ctx.copy_to(initial_d, res);
}

/// Emit a vector-by-scalar FP ternary operation using two intrinsics.
pub(crate) fn emit_vectors_by_scalar_op_f32_intrinsic(
    ctx: &mut ArmEmitterContext,
    inst32pt1: Intrinsic,
    inst64pt1: Intrinsic,
    inst32pt2: Intrinsic,
    inst64pt2: Intrinsic,
) {
    let op = read_a32_simd_reg(ctx);
    let inst1 = if (op.base.size & 1) != 0 {
        inst64pt1
    } else {
        inst32pt1
    };
    let inst2 = if (op.base.size & 1) != 0 {
        inst64pt2
    } else {
        inst32pt2
    };

    emit_vectors_by_scalar_op_simd32(ctx, |ctx, d, n, m| {
        let tmp = ctx.ctx.add_intrinsic(inst1, &[n, m]);
        ctx.ctx.add_intrinsic(inst2, &[d, tmp])
    });
}

// =========================================================================
// SSE pairwise intrinsic operations
// =========================================================================

/// Emit an SSE2 vector pairwise FP operation.
pub(crate) fn emit_sse2_vector_pairwise_op_f32(ctx: &mut ArmEmitterContext, inst32: Intrinsic) {
    emit_vector_binary_op_simd32(
        ctx,
        |ctx, n, m| {
            let unpck = ctx.ctx.add_intrinsic(Intrinsic::X86_UNPCKLPS, &[n, m]);
            let part0 = unpck;
            let part1 = ctx
                .ctx
                .add_intrinsic(Intrinsic::X86_MOVHLPS, &[unpck, unpck]);
            ctx.ctx.add_intrinsic(inst32, &[part0, part1])
        },
        0,
    );
}

// =========================================================================
// Polynomial multiply
// =========================================================================

/// Emit a polynomial multiply of two operands with element size `e_size`.
pub(crate) fn emit_polynomial_multiply(
    ctx: &mut ArmEmitterContext,
    op1: OperandId,
    op2: OperandId,
    e_size: u32,
) -> OperandId {
    assert!(e_size <= 32);

    let (mut result, op1, op2) = if e_size == 32 {
        let z = ctx.ctx.const_i64(0);
        let o1 = ctx.ctx.zero_extend32(OperandType::I64, op1);
        let o2 = ctx.ctx.zero_extend32(OperandType::I64, op2);
        (z, o1, o2)
    } else {
        let z = ctx.ctx.const_i32(0);
        (z, op1, op2)
    };

    let op_ty = ctx.ctx.operand(result).ty;

    for i in 0..e_size {
        let bit_const = ctx.ctx.const_typed(op_ty, 1i64 << i);
        let mask = ctx.ctx.bitwise_and(op1, bit_const);
        let product = ctx.ctx.multiply(op2, mask);
        result = ctx.ctx.bitwise_exclusive_or(result, product);
    }

    result
}
