// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! A32 SIMD arithmetic operations.
//!
//! Ported from `InstEmitSimdArithmetic32.cs`.

#![allow(
    dead_code,
    clippy::cast_possible_wrap,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::similar_names,
    clippy::missing_const_for_fn,
    clippy::needless_pass_by_ref_mut,
    clippy::redundant_pub_crate,
    clippy::too_many_arguments,
    clippy::too_many_lines,
    clippy::doc_markdown,
    clippy::match_same_arms,
    clippy::if_not_else,
    clippy::branches_sharing_code,
    clippy::useless_let_if_seq
)]

use crate::decoders::{Condition, OpCode32Simd, RegisterSize, SimdSelMode};
use crate::intermediate_repr::{Intrinsic, OperandId, OperandType};
use crate::translation::ArmEmitterContext;

use super::inst_emit_flow_helper::get_cond_true;
use super::inst_emit_helper::{get_int_a32, get_vec_a32};
use super::inst_emit_simd_helper::{
    EVEN_MASKS, ODD_MASKS, X86_PADD_INSTRUCTION, X86_PMAXS_INSTRUCTION, X86_PMAXU_INSTRUCTION,
    X86_PMINS_INSTRUCTION, X86_PMINU_INSTRUCTION, X86_PSUB_INSTRUCTION, ZERO_MASK,
    emit_count_set_bits_8, emit_float_abs, emit_soft_float_call, emit_sse2_vector_is_nan_op_f,
    emit_vector_insert, x86_get_all_elements_f32, x86_get_all_elements_f64, x86_get_elements,
    x86_get_scalar_f32, x86_get_scalar_f64,
};
use super::inst_emit_simd_helper::{
    emit_binary_signed_sat_q_add, emit_binary_signed_sat_q_sub, emit_binary_unsigned_sat_q_add,
    emit_binary_unsigned_sat_q_sub,
};
use super::inst_emit_simd_helper32::{
    emit_polynomial_multiply, emit_scalar_binary_op_f32_intrinsic, emit_scalar_binary_op_i32,
    emit_scalar_binary_op_simd32, emit_scalar_ternary_op_f32_two_intrinsics,
    emit_scalar_unary_op_f32_intrinsic, emit_scalar_unary_op_simd32,
    emit_sse2_vector_pairwise_op_f32, emit_vector_binary_long_op_i32,
    emit_vector_binary_op_f32_intrinsic, emit_vector_binary_op_i32, emit_vector_binary_op_simd32,
    emit_vector_binary_op_sx32, emit_vector_binary_op_zx32, emit_vector_binary_wide_op_i32,
    emit_vector_by_scalar_long_op_i32, emit_vector_by_scalar_op_f32_intrinsic,
    emit_vector_by_scalar_op_i32, emit_vector_extract_zx32, emit_vector_pairwise_long_op_i32,
    emit_vector_pairwise_ternary_long_op_i32, emit_vector_ternary_long_op_i32,
    emit_vector_ternary_op_f32, emit_vector_ternary_op_f32_intrinsic, emit_vector_ternary_op_zx32,
    emit_vector_unary_narrow_op32, emit_vector_unary_op_f32, emit_vector_unary_op_i32,
    emit_vector_unary_op_simd32, emit_vector_unary_op_sx32,
    emit_vectors_by_scalar_op_f32_intrinsic, emit_vectors_by_scalar_op_i32, insert_scalar,
    read_a32_simd, read_a32_simd_reg,
};
use super::inst_emit_simd_shift32::emit_sat_q;
use super::soft_fallback::polynomial_mult64_128;

// =========================================================================
// Private helpers
// =========================================================================

/// Emit absolute value: `|value|`.
fn emit_abs(ctx: &mut ArmEmitterContext, value: OperandId) -> OperandId {
    let ty = ctx.ctx.operand(value).ty;
    let zero = ctx.ctx.const_typed(ty, 0);
    let is_positive = ctx.ctx.i_compare_greater_or_equal(value, zero);
    let neg = ctx.ctx.negate(value);
    ctx.ctx.conditional_select(is_positive, value, neg)
}

/// Compute the byte-level mask sequences for VEXT (PSHUFB-based).
fn mask_helper_byte_sequence(start: i32, length: i32, start_byte: i32) -> (i64, i64) {
    let end = start + length;
    let mut b = start_byte;
    let mut result: i64 = 0;
    let mut result2: i64 = 0;
    for i in 0..8 {
        let val = if i >= end || i < start {
            0x80_i64
        } else {
            let v = i64::from(b);
            b += 1;
            v
        };
        result |= val << (i * 8);
    }
    for i in 8..16 {
        let val = if i >= end || i < start {
            0x80_i64
        } else {
            let v = i64::from(b);
            b += 1;
            v
        };
        result2 |= val << ((i - 8) * 8);
    }
    (result2, result)
}

/// SSSE3 pairwise operation for A32 vectors.
fn emit_ssse3_vector_pairwise_op32(ctx: &mut ArmEmitterContext, inst: &[Intrinsic]) {
    let op = read_a32_simd_reg(ctx);
    let size = op.base.size as usize;

    emit_vector_binary_op_simd32(
        ctx,
        |ctx, n, m| {
            if op.base.register_size == RegisterSize::Simd64 {
                let zero_even_mask = x86_get_elements(ctx, ZERO_MASK, EVEN_MASKS[size]);
                let zero_odd_mask = x86_get_elements(ctx, ZERO_MASK, ODD_MASKS[size]);

                let m_n = ctx.ctx.add_intrinsic(Intrinsic::X86_PUNPCKLQDQ, &[n, m]);

                let left = ctx
                    .ctx
                    .add_intrinsic(Intrinsic::X86_PSHUFB, &[m_n, zero_even_mask]);
                let right = ctx
                    .ctx
                    .add_intrinsic(Intrinsic::X86_PSHUFB, &[m_n, zero_odd_mask]);

                ctx.ctx.add_intrinsic(inst[size], &[left, right])
            } else if size < 3 {
                let odd_even_mask = x86_get_elements(ctx, ODD_MASKS[size], EVEN_MASKS[size]);

                let odd_even_n = ctx
                    .ctx
                    .add_intrinsic(Intrinsic::X86_PSHUFB, &[n, odd_even_mask]);
                let odd_even_m = ctx
                    .ctx
                    .add_intrinsic(Intrinsic::X86_PSHUFB, &[m, odd_even_mask]);

                let left = ctx
                    .ctx
                    .add_intrinsic(Intrinsic::X86_PUNPCKLQDQ, &[odd_even_n, odd_even_m]);
                let right = ctx
                    .ctx
                    .add_intrinsic(Intrinsic::X86_PUNPCKHQDQ, &[odd_even_n, odd_even_m]);

                ctx.ctx.add_intrinsic(inst[size], &[left, right])
            } else {
                let left = ctx.ctx.add_intrinsic(Intrinsic::X86_PUNPCKLQDQ, &[n, m]);
                let right = ctx.ctx.add_intrinsic(Intrinsic::X86_PUNPCKHQDQ, &[n, m]);

                ctx.ctx.add_intrinsic(inst[3], &[left, right])
            }
        },
        0,
    );
}

/// SSE4.1 max/min number operation (F32/F64 scalar or vector).
fn emit_sse41_max_min_num_op_f32(ctx: &mut ArmEmitterContext, is_max_num: bool, scalar: bool) {
    let op = read_a32_simd(ctx);
    let size_f = op.size & 1;

    let generic_emit = |ctx: &mut ArmEmitterContext, n: OperandId, m: OperandId| -> OperandId {
        let n_num = ctx.ctx.copy(n);
        let m_num = ctx.ctx.copy(m);

        let (n_qnan_mask, _) = emit_sse2_vector_is_nan_op_f(ctx, n_num, Some(true));
        let (m_qnan_mask, _) = emit_sse2_vector_is_nan_op_f(ctx, m_num, Some(true));

        if size_f == 0 {
            let neg_inf_mask = if is_max_num {
                x86_get_all_elements_f32(ctx, f32::NEG_INFINITY)
            } else {
                x86_get_all_elements_f32(ctx, f32::INFINITY)
            };

            let n_mask = ctx
                .ctx
                .add_intrinsic(Intrinsic::X86_ANDNPS, &[m_qnan_mask, n_qnan_mask]);
            let m_mask = ctx
                .ctx
                .add_intrinsic(Intrinsic::X86_ANDNPS, &[n_qnan_mask, m_qnan_mask]);

            let n_num = ctx
                .ctx
                .add_intrinsic(Intrinsic::X86_BLENDVPS, &[n_num, neg_inf_mask, n_mask]);
            let m_num = ctx
                .ctx
                .add_intrinsic(Intrinsic::X86_BLENDVPS, &[m_num, neg_inf_mask, m_mask]);

            let inst = if is_max_num {
                Intrinsic::X86_MAXPS
            } else {
                Intrinsic::X86_MINPS
            };
            ctx.ctx.add_intrinsic(inst, &[n_num, m_num])
        } else {
            let neg_inf_mask = if is_max_num {
                x86_get_all_elements_f64(ctx, f64::NEG_INFINITY)
            } else {
                x86_get_all_elements_f64(ctx, f64::INFINITY)
            };

            let n_mask = ctx
                .ctx
                .add_intrinsic(Intrinsic::X86_ANDNPD, &[m_qnan_mask, n_qnan_mask]);
            let m_mask = ctx
                .ctx
                .add_intrinsic(Intrinsic::X86_ANDNPD, &[n_qnan_mask, m_qnan_mask]);

            let n_num = ctx
                .ctx
                .add_intrinsic(Intrinsic::X86_BLENDVPD, &[n_num, neg_inf_mask, n_mask]);
            let m_num = ctx
                .ctx
                .add_intrinsic(Intrinsic::X86_BLENDVPD, &[m_num, neg_inf_mask, m_mask]);

            let inst = if is_max_num {
                Intrinsic::X86_MAXPD
            } else {
                Intrinsic::X86_MINPD
            };
            ctx.ctx.add_intrinsic(inst, &[n_num, m_num])
        }
    };

    if scalar {
        emit_scalar_binary_op_simd32(ctx, generic_emit);
    } else {
        emit_vector_binary_op_simd32(ctx, generic_emit, -1);
    }
}

/// Saturating add/sub binary operation for A32 SIMD.
fn emit_saturating_add_sub_binary_op(ctx: &mut ArmEmitterContext, add: bool, signed: bool) {
    let curr = ctx.curr_op.expect("no current opcode");
    let simd_op = curr.as_a32_simd();
    let size = match simd_op {
        OpCode32Simd::Simd(d)
        | OpCode32Simd::SimdCmpZ(d)
        | OpCode32Simd::SimdSqrte(d)
        | OpCode32Simd::SimdMovn(d) => d.size,
        OpCode32Simd::SimdReg(d) | OpCode32Simd::SimdBinary(d) | OpCode32Simd::SimdRegWide(d) => {
            d.simd.size
        }
        _ => panic!("unexpected opcode for saturating add/sub"),
    };

    emit_vector_binary_op_i32(
        ctx,
        |ctx, ne, me| {
            if size <= 2 {
                let mut ne = ne;
                let mut me = me;
                if size == 2 {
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

                let res = if add {
                    ctx.ctx.add(ne, me)
                } else {
                    ctx.ctx.subtract(ne, me)
                };

                let res = emit_sat_q(ctx, res, 8 << size, true, signed);

                if size == 2 {
                    ctx.ctx.convert_i64_to_i32(res)
                } else {
                    res
                }
            } else if add {
                if signed {
                    emit_binary_signed_sat_q_add(ctx, ne, me)
                } else {
                    emit_binary_unsigned_sat_q_add(ctx, ne, me)
                }
            } else if signed {
                emit_binary_signed_sat_q_sub(ctx, ne, me)
            } else {
                emit_binary_unsigned_sat_q_sub(ctx, ne, me)
            }
        },
        signed,
    );
}

// =========================================================================
// Public emitters
// =========================================================================

/// VABD (integer).
pub fn emit_vabd_i(ctx: &mut ArmEmitterContext) {
    let op = read_a32_simd(ctx);
    emit_vector_binary_op_i32(
        ctx,
        |ctx, op1, op2| {
            let diff = ctx.ctx.subtract(op1, op2);
            emit_abs(ctx, diff)
        },
        !op.u_flag,
    );
}

/// VABDL (integer, long).
pub fn emit_vabdl_i(ctx: &mut ArmEmitterContext) {
    let curr = ctx.curr_op.expect("no current opcode");
    let u_flag = match curr.as_a32_simd() {
        OpCode32Simd::SimdRegLong(d) => d.simd_reg.simd.u_flag,
        _ => panic!("expected SimdRegLong opcode"),
    };
    emit_vector_binary_long_op_i32(
        ctx,
        |ctx, op1, op2| {
            let diff = ctx.ctx.subtract(op1, op2);
            emit_abs(ctx, diff)
        },
        !u_flag,
    );
}

/// VABS (scalar float).
pub fn emit_vabs_s(ctx: &mut ArmEmitterContext) {
    // Host intrinsic emitted directly; the C# runtime CPU-feature / FastFP gate is unnecessary on this port's target host.
    emit_scalar_unary_op_simd32(ctx, |ctx, m| {
        let (_, _, size) = super::inst_emit_simd_helper32::read_a32_simd_s(ctx);
        emit_float_abs(ctx, m, (size & 1) == 0, false)
    });
}

/// VABS (vector, float + integer).
pub fn emit_vabs_v(ctx: &mut ArmEmitterContext) {
    let op = read_a32_simd(ctx);

    if op.f {
        // Host intrinsic emitted directly; the C# runtime CPU-feature / FastFP gate is unnecessary on this port's target host.
        emit_vector_unary_op_simd32(ctx, |ctx, m| {
            emit_float_abs(ctx, m, (op.size & 1) == 0, true)
        });
    } else {
        emit_vector_unary_op_sx32(ctx, emit_abs);
    }
}

/// VADD (scalar float).
pub fn emit_vadd_s(ctx: &mut ArmEmitterContext) {
    // Host intrinsic emitted directly; the C# runtime CPU-feature / FastFP gate is unnecessary on this port's target host.
    emit_scalar_binary_op_f32_intrinsic(ctx, Intrinsic::X86_ADDSS, Intrinsic::X86_ADDSD);
}

/// VADD (vector float).
pub fn emit_vadd_v(ctx: &mut ArmEmitterContext) {
    // Host intrinsic emitted directly; the C# runtime CPU-feature / FastFP gate is unnecessary on this port's target host.
    emit_vector_binary_op_f32_intrinsic(ctx, Intrinsic::X86_ADDPS, Intrinsic::X86_ADDPD);
}

/// VADD (integer).
pub fn emit_vadd_i(ctx: &mut ArmEmitterContext) {
    let op = read_a32_simd(ctx);
    // Host intrinsic emitted directly; the C# runtime CPU-feature / FastFP gate is unnecessary on this port's target host.
    emit_vector_binary_op_simd32(
        ctx,
        |ctx, op1, op2| {
            ctx.ctx
                .add_intrinsic(X86_PADD_INSTRUCTION[op.size as usize], &[op1, op2])
        },
        -1,
    );
}

/// VADDL (integer long).
pub fn emit_vaddl_i(ctx: &mut ArmEmitterContext) {
    let curr = ctx.curr_op.expect("no current opcode");
    let u_flag = match curr.as_a32_simd() {
        OpCode32Simd::SimdRegLong(d) => d.simd_reg.simd.u_flag,
        _ => panic!("expected SimdRegLong opcode"),
    };
    emit_vector_binary_long_op_i32(ctx, |ctx, op1, op2| ctx.ctx.add(op1, op2), !u_flag);
}

/// VADDW (integer wide).
pub fn emit_vaddw_i(ctx: &mut ArmEmitterContext) {
    let curr = ctx.curr_op.expect("no current opcode");
    let u_flag = match curr.as_a32_simd() {
        OpCode32Simd::SimdReg(d) | OpCode32Simd::SimdBinary(d) | OpCode32Simd::SimdRegWide(d) => {
            d.simd.u_flag
        }
        _ => panic!("expected SimdRegWide opcode"),
    };
    emit_vector_binary_wide_op_i32(ctx, |ctx, op1, op2| ctx.ctx.add(op1, op2), !u_flag);
}

/// VCNT (count set bits per byte).
pub fn emit_vcnt(ctx: &mut ArmEmitterContext) {
    let op = read_a32_simd(ctx);
    let mut res = get_vec_a32(ctx, op.qd);
    let elems = op.bytes_count;

    for index in 0..elems {
        let me = emit_vector_extract_zx32(ctx, op.qm, op.im + index, op.size);

        // Host intrinsic emitted directly; the C# runtime CPU-feature / FastFP gate is unnecessary on this port's target host.
        let de = emit_count_set_bits_8(ctx, me);

        res = emit_vector_insert(ctx, res, de, (op.id + index) as u32, op.size);
    }

    let d = get_vec_a32(ctx, op.qd);
    ctx.ctx.copy_to(d, res);
}

/// VDUP (duplicate GP register to SIMD register).
pub fn emit_vdup(ctx: &mut ArmEmitterContext) {
    let curr = ctx.curr_op.expect("no current opcode");
    let simd_op = curr.as_a32_simd();
    let (vd, rt, size, q) = match simd_op {
        OpCode32Simd::SimdDupGp(d) => (d.vd, d.rt, d.size, d.q),
        _ => panic!("expected SimdDupGP opcode"),
    };

    let mut insert = get_int_a32(ctx, rt as i32);

    // Zero extend into an I64, then replicate.
    insert = match size {
        2 => {
            let ext = ctx.ctx.zero_extend32(OperandType::I64, insert);
            let k = ctx.ctx.const_i64(0x0000_0001_0000_0001_u64 as i64);
            ctx.ctx.multiply(ext, k)
        }
        1 => {
            let ext = ctx.ctx.zero_extend16(OperandType::I64, insert);
            let k = ctx.ctx.const_i64(0x0001_0001_0001_0001_u64 as i64);
            ctx.ctx.multiply(ext, k)
        }
        0 => {
            let ext = ctx.ctx.zero_extend8(OperandType::I64, insert);
            let k = ctx.ctx.const_i64(0x0101_0101_0101_0101_u64 as i64);
            ctx.ctx.multiply(ext, k)
        }
        _ => panic!("Invalid Vdup size \"{size}\"."),
    };

    insert_scalar(ctx, vd, insert);
    if q {
        insert_scalar(ctx, vd + 1, insert);
    }
}

/// VDUP (duplicate element to SIMD register).
pub fn emit_vdup_1(ctx: &mut ArmEmitterContext) {
    let curr = ctx.curr_op.expect("no current opcode");
    let simd_op = curr.as_a32_simd();
    let (vd, vm, size, q, index) = match simd_op {
        OpCode32Simd::SimdDupElem(d) => (d.vd, d.vm, d.size, d.q, d.index),
        _ => panic!("expected SimdDupElem opcode"),
    };

    let extract_index = ((vm & 1) << (3 - size)) + index;
    let insert = emit_vector_extract_zx32(ctx, (vm >> 1) as i32, extract_index as i32, size);

    // Zero extend into an I64, then replicate.
    let insert = match size {
        2 => {
            let ext = ctx.ctx.zero_extend32(OperandType::I64, insert);
            let k = ctx.ctx.const_i64(0x0000_0001_0000_0001_u64 as i64);
            ctx.ctx.multiply(ext, k)
        }
        1 => {
            let ext = ctx.ctx.zero_extend16(OperandType::I64, insert);
            let k = ctx.ctx.const_i64(0x0001_0001_0001_0001_u64 as i64);
            ctx.ctx.multiply(ext, k)
        }
        0 => {
            let ext = ctx.ctx.zero_extend8(OperandType::I64, insert);
            let k = ctx.ctx.const_i64(0x0101_0101_0101_0101_u64 as i64);
            ctx.ctx.multiply(ext, k)
        }
        _ => panic!("Invalid Vdup size \"{size}\"."),
    };

    insert_scalar(ctx, vd, insert);
    if q {
        insert_scalar(ctx, vd | 1, insert);
    }
}

/// VEXT (vector extract / byte-level concatenation).
pub fn emit_vext(ctx: &mut ArmEmitterContext) {
    let curr = ctx.curr_op.expect("no current opcode");
    let simd_op = curr.as_a32_simd();
    let (q, immediate) = match simd_op {
        OpCode32Simd::SimdExt(d) => (d.simd_reg.simd.q, d.immediate),
        _ => panic!("expected SimdExt opcode"),
    };
    let op = read_a32_simd_reg(ctx);
    let elems = op.base.bytes_count;
    let byte_off = immediate as i32;

    // Host intrinsic emitted directly; the C# runtime CPU-feature / FastFP gate is unnecessary on this port's target host.
    emit_vector_binary_op_simd32(
        ctx,
        |ctx, n, m| {
            let (n_mask_high, n_mask_low) =
                mask_helper_byte_sequence(0, elems - byte_off, byte_off);
            let (mut m_mask_high, m_mask_low) =
                mask_helper_byte_sequence(elems - byte_off, byte_off, 0);
            let n_mask_high_final;

            if !q {
                let n_mask_high_adj = n_mask_low + 0x0808_0808_0808_0808_i64;
                n_mask_high_final = n_mask_high_adj;
                m_mask_high = m_mask_low + 0x0808_0808_0808_0808_i64;
            } else {
                n_mask_high_final = n_mask_high;
                // m_mask_high already set
            }
            let _ = m_mask_low;

            let n_mask = x86_get_elements(ctx, n_mask_high_final, n_mask_low);
            let m_mask = x86_get_elements(ctx, m_mask_high, m_mask_low);
            let n_part = ctx.ctx.add_intrinsic(Intrinsic::X86_PSHUFB, &[n, n_mask]);
            let m_part = ctx.ctx.add_intrinsic(Intrinsic::X86_PSHUFB, &[m, m_mask]);

            ctx.ctx.add_intrinsic(Intrinsic::X86_POR, &[n_part, m_part])
        },
        0,
    );
}

/// VFMA (scalar, fused multiply-add).
pub fn emit_vfma_s(ctx: &mut ArmEmitterContext) {
    // Host intrinsic emitted directly; the C# runtime CPU-feature / FastFP gate is unnecessary on this port's target host.
    emit_scalar_ternary_op_f32_two_intrinsics(
        ctx,
        Intrinsic::X86_MULSS,
        Intrinsic::X86_MULSD,
        Intrinsic::X86_ADDSS,
        Intrinsic::X86_ADDSD,
        false,
    );
}

/// VFMA (vector, fused multiply-add).
pub fn emit_vfma_v(ctx: &mut ArmEmitterContext) {
    // Host intrinsic emitted directly; the C# runtime CPU-feature / FastFP gate is unnecessary on this port's target host.
    emit_vector_ternary_op_f32(ctx, |ctx, op1, op2, op3| {
        let prod = ctx.ctx.multiply(op2, op3);
        ctx.ctx.add(op1, prod)
    });
}

/// VFMS (scalar, fused multiply-sub).
pub fn emit_vfms_s(ctx: &mut ArmEmitterContext) {
    // Host intrinsic emitted directly; the C# runtime CPU-feature / FastFP gate is unnecessary on this port's target host.
    emit_scalar_ternary_op_f32_two_intrinsics(
        ctx,
        Intrinsic::X86_MULSS,
        Intrinsic::X86_MULSD,
        Intrinsic::X86_SUBSS,
        Intrinsic::X86_SUBSD,
        false,
    );
}

/// VFMS (vector, fused multiply-sub).
pub fn emit_vfms_v(ctx: &mut ArmEmitterContext) {
    // Host intrinsic emitted directly; the C# runtime CPU-feature / FastFP gate is unnecessary on this port's target host.
    emit_vector_ternary_op_f32(ctx, |ctx, op1, op2, op3| {
        let prod = ctx.ctx.multiply(op2, op3);
        ctx.ctx.subtract(op1, prod)
    });
}

/// VFNMA (scalar, fused negated multiply-add).
pub fn emit_vfnma_s(ctx: &mut ArmEmitterContext) {
    // Host intrinsic emitted directly; the C# runtime CPU-feature / FastFP gate is unnecessary on this port's target host.
    emit_scalar_ternary_op_f32_two_intrinsics(
        ctx,
        Intrinsic::X86_MULSS,
        Intrinsic::X86_MULSD,
        Intrinsic::X86_SUBSS,
        Intrinsic::X86_SUBSD,
        true,
    );
}

/// VFNMS (scalar, fused negated multiply-sub).
pub fn emit_vfnms_s(ctx: &mut ArmEmitterContext) {
    // Host intrinsic emitted directly; the C# runtime CPU-feature / FastFP gate is unnecessary on this port's target host.
    emit_scalar_ternary_op_f32_two_intrinsics(
        ctx,
        Intrinsic::X86_MULSS,
        Intrinsic::X86_MULSD,
        Intrinsic::X86_ADDSS,
        Intrinsic::X86_ADDSD,
        true,
    );
}

/// VHADD (halving add).
pub fn emit_vhadd(ctx: &mut ArmEmitterContext) {
    let op = read_a32_simd(ctx);
    if op.u_flag {
        emit_vector_binary_op_zx32(ctx, |ctx, op1, op2| {
            let sum = ctx.ctx.add(op1, op2);
            let one = ctx.ctx.const_typed(ctx.ctx.operand(sum).ty, 1);
            ctx.ctx.shift_right_ui(sum, one)
        });
    } else {
        emit_vector_binary_op_sx32(ctx, |ctx, op1, op2| {
            let sum = ctx.ctx.add(op1, op2);
            let one = ctx.ctx.const_typed(ctx.ctx.operand(sum).ty, 1);
            ctx.ctx.shift_right_si(sum, one)
        });
    }
}

/// VMOV (scalar float move).
pub fn emit_vmov_s(ctx: &mut ArmEmitterContext) {
    // Host intrinsic emitted directly; the C# runtime CPU-feature / FastFP gate is unnecessary on this port's target host.
    emit_scalar_unary_op_simd32(ctx, |_ctx, m| m);
}

/// VMOVN (vector narrow).
pub fn emit_vmovn(ctx: &mut ArmEmitterContext) {
    emit_vector_unary_narrow_op32(ctx, |_ctx, op1| op1, false);
}

/// VNEG (scalar float negate).
pub fn emit_vneg_s(ctx: &mut ArmEmitterContext) {
    // Host intrinsic emitted directly; the C# runtime CPU-feature / FastFP gate is unnecessary on this port's target host.
    emit_scalar_unary_op_simd32(ctx, |ctx, m| {
        let (_, _, size) = super::inst_emit_simd_helper32::read_a32_simd_s(ctx);
        if (size & 1) == 0 {
            let mask = x86_get_scalar_f32(ctx, -0_f32);
            ctx.ctx.add_intrinsic(Intrinsic::X86_XORPS, &[mask, m])
        } else {
            let mask = x86_get_scalar_f64(ctx, -0_f64);
            ctx.ctx.add_intrinsic(Intrinsic::X86_XORPD, &[mask, m])
        }
    });
}

/// VNMUL (scalar negated multiply).
pub fn emit_vnmul_s(ctx: &mut ArmEmitterContext) {
    // Host intrinsic emitted directly; the C# runtime CPU-feature / FastFP gate is unnecessary on this port's target host.
    emit_scalar_binary_op_simd32(ctx, |ctx, n, m| {
        let (_, _, _, size) = super::inst_emit_simd_helper32::read_a32_simd_reg_s(ctx);
        if (size & 1) == 0 {
            let res = ctx.ctx.add_intrinsic(Intrinsic::X86_MULSS, &[n, m]);
            let mask = x86_get_scalar_f32(ctx, -0_f32);
            ctx.ctx.add_intrinsic(Intrinsic::X86_XORPS, &[mask, res])
        } else {
            let res = ctx.ctx.add_intrinsic(Intrinsic::X86_MULSD, &[n, m]);
            let mask = x86_get_scalar_f64(ctx, -0_f64);
            ctx.ctx.add_intrinsic(Intrinsic::X86_XORPD, &[mask, res])
        }
    });
}

/// VNMLA (scalar negated multiply-add).
pub fn emit_vnmla_s(ctx: &mut ArmEmitterContext) {
    // Host intrinsic emitted directly; the C# runtime CPU-feature / FastFP gate is unnecessary on this port's target host.
    emit_scalar_ternary_op_f32_two_intrinsics(
        ctx,
        Intrinsic::X86_MULSS,
        Intrinsic::X86_MULSD,
        Intrinsic::X86_SUBSS,
        Intrinsic::X86_SUBSD,
        true,
    );
}

/// VNMLS (scalar negated multiply-sub).
pub fn emit_vnmls_s(ctx: &mut ArmEmitterContext) {
    // Host intrinsic emitted directly; the C# runtime CPU-feature / FastFP gate is unnecessary on this port's target host.
    emit_scalar_ternary_op_f32_two_intrinsics(
        ctx,
        Intrinsic::X86_MULSS,
        Intrinsic::X86_MULSD,
        Intrinsic::X86_ADDSS,
        Intrinsic::X86_ADDSD,
        true,
    );
}

/// VNEG (vector, float + integer).
pub fn emit_vneg_v(ctx: &mut ArmEmitterContext) {
    let op = read_a32_simd(ctx);

    if op.f {
        // Host intrinsic emitted directly; the C# runtime CPU-feature / FastFP gate is unnecessary on this port's target host.
        emit_vector_unary_op_simd32(ctx, |ctx, m| {
            if (op.size & 1) == 0 {
                let mask = x86_get_all_elements_f32(ctx, -0_f32);
                ctx.ctx.add_intrinsic(Intrinsic::X86_XORPS, &[mask, m])
            } else {
                let mask = x86_get_all_elements_f64(ctx, -0_f64);
                ctx.ctx.add_intrinsic(Intrinsic::X86_XORPD, &[mask, m])
            }
        });
    } else {
        emit_vector_unary_op_sx32(ctx, |ctx, op1| ctx.ctx.negate(op1));
    }
}

/// VDIV (scalar float divide).
pub fn emit_vdiv_s(ctx: &mut ArmEmitterContext) {
    // Host intrinsic emitted directly; the C# runtime CPU-feature / FastFP gate is unnecessary on this port's target host.
    emit_scalar_binary_op_f32_intrinsic(ctx, Intrinsic::X86_DIVSS, Intrinsic::X86_DIVSD);
}

/// VMAXNM (scalar float max number).
pub fn emit_vmaxnm_s(ctx: &mut ArmEmitterContext) {
    // Host intrinsic emitted directly; the C# runtime CPU-feature / FastFP gate is unnecessary on this port's target host.
    emit_sse41_max_min_num_op_f32(ctx, true, true);
}

/// VMAXNM (vector float max number).
pub fn emit_vmaxnm_v(ctx: &mut ArmEmitterContext) {
    // Host intrinsic emitted directly; the C# runtime CPU-feature / FastFP gate is unnecessary on this port's target host.
    emit_sse41_max_min_num_op_f32(ctx, true, false);
}

/// VMINNM (scalar float min number).
pub fn emit_vminnm_s(ctx: &mut ArmEmitterContext) {
    // Host intrinsic emitted directly; the C# runtime CPU-feature / FastFP gate is unnecessary on this port's target host.
    emit_sse41_max_min_num_op_f32(ctx, false, true);
}

/// VMINNM (vector float min number).
pub fn emit_vminnm_v(ctx: &mut ArmEmitterContext) {
    // Host intrinsic emitted directly; the C# runtime CPU-feature / FastFP gate is unnecessary on this port's target host.
    emit_sse41_max_min_num_op_f32(ctx, false, false);
}

/// VMAX (vector float).
pub fn emit_vmax_v(ctx: &mut ArmEmitterContext) {
    // Host intrinsic emitted directly; the C# runtime CPU-feature / FastFP gate is unnecessary on this port's target host.
    emit_vector_binary_op_f32_intrinsic(ctx, Intrinsic::X86_MAXPS, Intrinsic::X86_MAXPD);
}

/// VMAX (integer).
pub fn emit_vmax_i(ctx: &mut ArmEmitterContext) {
    let op = read_a32_simd(ctx);
    // Host intrinsic emitted directly; the C# runtime CPU-feature / FastFP gate is unnecessary on this port's target host.
    if op.u_flag {
        emit_vector_binary_op_simd32(
            ctx,
            |ctx, op1, op2| {
                ctx.ctx
                    .add_intrinsic(X86_PMAXU_INSTRUCTION[op.size as usize], &[op1, op2])
            },
            -1,
        );
    } else {
        emit_vector_binary_op_simd32(
            ctx,
            |ctx, op1, op2| {
                ctx.ctx
                    .add_intrinsic(X86_PMAXS_INSTRUCTION[op.size as usize], &[op1, op2])
            },
            -1,
        );
    }
}

/// VMIN (vector float).
pub fn emit_vmin_v(ctx: &mut ArmEmitterContext) {
    // Host intrinsic emitted directly; the C# runtime CPU-feature / FastFP gate is unnecessary on this port's target host.
    emit_vector_binary_op_f32_intrinsic(ctx, Intrinsic::X86_MINPS, Intrinsic::X86_MINPD);
}

/// VMIN (integer).
pub fn emit_vmin_i(ctx: &mut ArmEmitterContext) {
    let op = read_a32_simd(ctx);
    // Host intrinsic emitted directly; the C# runtime CPU-feature / FastFP gate is unnecessary on this port's target host.
    if op.u_flag {
        emit_vector_binary_op_simd32(
            ctx,
            |ctx, op1, op2| {
                ctx.ctx
                    .add_intrinsic(X86_PMINU_INSTRUCTION[op.size as usize], &[op1, op2])
            },
            -1,
        );
    } else {
        emit_vector_binary_op_simd32(
            ctx,
            |ctx, op1, op2| {
                ctx.ctx
                    .add_intrinsic(X86_PMINS_INSTRUCTION[op.size as usize], &[op1, op2])
            },
            -1,
        );
    }
}

/// VMLA (scalar float multiply-add).
pub fn emit_vmla_s(ctx: &mut ArmEmitterContext) {
    // Host intrinsic emitted directly; the C# runtime CPU-feature / FastFP gate is unnecessary on this port's target host.
    emit_scalar_ternary_op_f32_two_intrinsics(
        ctx,
        Intrinsic::X86_MULSS,
        Intrinsic::X86_MULSD,
        Intrinsic::X86_ADDSS,
        Intrinsic::X86_ADDSD,
        false,
    );
}

/// VMLA (vector float multiply-add).
pub fn emit_vmla_v(ctx: &mut ArmEmitterContext) {
    // Host intrinsic emitted directly; the C# runtime CPU-feature / FastFP gate is unnecessary on this port's target host.
    emit_vector_ternary_op_f32_intrinsic(
        ctx,
        Intrinsic::X86_MULPS,
        Intrinsic::X86_MULPD,
        Intrinsic::X86_ADDPS,
        Intrinsic::X86_ADDPD,
    );
}

/// VMLA (integer multiply-add).
pub fn emit_vmla_i(ctx: &mut ArmEmitterContext) {
    emit_vector_ternary_op_zx32(ctx, |ctx, op1, op2, op3| {
        let prod = ctx.ctx.multiply(op2, op3);
        ctx.ctx.add(op1, prod)
    });
}

/// VMLA (by scalar element).
pub fn emit_vmla_1(ctx: &mut ArmEmitterContext) {
    let op = read_a32_simd(ctx);
    if op.f {
        // Host intrinsic emitted directly; the C# runtime CPU-feature / FastFP gate is unnecessary on this port's target host.
        emit_vectors_by_scalar_op_f32_intrinsic(
            ctx,
            Intrinsic::X86_MULPS,
            Intrinsic::X86_MULPD,
            Intrinsic::X86_ADDPS,
            Intrinsic::X86_ADDPD,
        );
    } else {
        emit_vectors_by_scalar_op_i32(
            ctx,
            |ctx, op1, op2, op3| {
                let prod = ctx.ctx.multiply(op2, op3);
                ctx.ctx.add(op1, prod)
            },
            false,
        );
    }
}

/// VMLAL (integer multiply-add long).
pub fn emit_vmlal_i(ctx: &mut ArmEmitterContext) {
    let curr = ctx.curr_op.expect("no current opcode");
    let u_flag = match curr.as_a32_simd() {
        OpCode32Simd::SimdReg(d) | OpCode32Simd::SimdBinary(d) | OpCode32Simd::SimdRegWide(d) => {
            d.simd.u_flag
        }
        OpCode32Simd::SimdRegLong(d) => d.simd_reg.simd.u_flag,
        _ => panic!("expected SimdReg or SimdRegLong opcode"),
    };
    emit_vector_ternary_long_op_i32(
        ctx,
        |ctx, d, n, m| {
            let prod = ctx.ctx.multiply(n, m);
            ctx.ctx.add(d, prod)
        },
        !u_flag,
    );
}

/// VMLS (scalar float multiply-sub).
pub fn emit_vmls_s(ctx: &mut ArmEmitterContext) {
    // Host intrinsic emitted directly; the C# runtime CPU-feature / FastFP gate is unnecessary on this port's target host.
    emit_scalar_ternary_op_f32_two_intrinsics(
        ctx,
        Intrinsic::X86_MULSS,
        Intrinsic::X86_MULSD,
        Intrinsic::X86_SUBSS,
        Intrinsic::X86_SUBSD,
        false,
    );
}

/// VMLS (vector float multiply-sub).
pub fn emit_vmls_v(ctx: &mut ArmEmitterContext) {
    // Host intrinsic emitted directly; the C# runtime CPU-feature / FastFP gate is unnecessary on this port's target host.
    emit_vector_ternary_op_f32_intrinsic(
        ctx,
        Intrinsic::X86_MULPS,
        Intrinsic::X86_MULPD,
        Intrinsic::X86_SUBPS,
        Intrinsic::X86_SUBPD,
    );
}

/// VMLS (integer multiply-sub).
pub fn emit_vmls_i(ctx: &mut ArmEmitterContext) {
    emit_vector_ternary_op_zx32(ctx, |ctx, op1, op2, op3| {
        let prod = ctx.ctx.multiply(op2, op3);
        ctx.ctx.subtract(op1, prod)
    });
}

/// VMLS (by scalar element).
pub fn emit_vmls_1(ctx: &mut ArmEmitterContext) {
    let op = read_a32_simd(ctx);
    if op.f {
        // Host intrinsic emitted directly; the C# runtime CPU-feature / FastFP gate is unnecessary on this port's target host.
        emit_vectors_by_scalar_op_f32_intrinsic(
            ctx,
            Intrinsic::X86_MULPS,
            Intrinsic::X86_MULPD,
            Intrinsic::X86_SUBPS,
            Intrinsic::X86_SUBPD,
        );
    } else {
        emit_vectors_by_scalar_op_i32(
            ctx,
            |ctx, op1, op2, op3| {
                let prod = ctx.ctx.multiply(op2, op3);
                ctx.ctx.subtract(op1, prod)
            },
            false,
        );
    }
}

/// VMLSL (integer multiply-sub long).
pub fn emit_vmlsl_i(ctx: &mut ArmEmitterContext) {
    let curr = ctx.curr_op.expect("no current opcode");
    let u_flag = match curr.as_a32_simd() {
        OpCode32Simd::SimdReg(d) | OpCode32Simd::SimdBinary(d) | OpCode32Simd::SimdRegWide(d) => {
            d.simd.u_flag
        }
        OpCode32Simd::SimdRegLong(d) => d.simd_reg.simd.u_flag,
        _ => panic!("expected SimdReg or SimdRegLong opcode"),
    };
    emit_vector_ternary_long_op_i32(
        ctx,
        |ctx, op_d, op1, op2| {
            let prod = ctx.ctx.multiply(op1, op2);
            ctx.ctx.subtract(op_d, prod)
        },
        !u_flag,
    );
}

/// VMUL (scalar float multiply).
pub fn emit_vmul_s(ctx: &mut ArmEmitterContext) {
    // Host intrinsic emitted directly; the C# runtime CPU-feature / FastFP gate is unnecessary on this port's target host.
    emit_scalar_binary_op_f32_intrinsic(ctx, Intrinsic::X86_MULSS, Intrinsic::X86_MULSD);
}

/// VMUL (vector float multiply).
pub fn emit_vmul_v(ctx: &mut ArmEmitterContext) {
    // Host intrinsic emitted directly; the C# runtime CPU-feature / FastFP gate is unnecessary on this port's target host.
    emit_vector_binary_op_f32_intrinsic(ctx, Intrinsic::X86_MULPS, Intrinsic::X86_MULPD);
}

/// VMUL (integer).
pub fn emit_vmul_i(ctx: &mut ArmEmitterContext) {
    let op = read_a32_simd(ctx);
    if op.u_flag {
        // Polynomial mode.
        emit_vector_binary_op_zx32(ctx, |ctx, op1, op2| {
            emit_polynomial_multiply(ctx, op1, op2, 8 << op.size)
        });
    } else {
        emit_vector_binary_op_sx32(ctx, |ctx, op1, op2| ctx.ctx.multiply(op1, op2));
    }
}

/// VMUL (by scalar element).
pub fn emit_vmul_1(ctx: &mut ArmEmitterContext) {
    let op = read_a32_simd(ctx);
    if op.f {
        // Host intrinsic emitted directly; the C# runtime CPU-feature / FastFP gate is unnecessary on this port's target host.
        emit_vector_by_scalar_op_f32_intrinsic(ctx, Intrinsic::X86_MULPS, Intrinsic::X86_MULPD);
    } else {
        emit_vector_by_scalar_op_i32(ctx, |ctx, op1, op2| ctx.ctx.multiply(op1, op2), false);
    }
}

/// VMULL (by scalar element, long).
pub fn emit_vmull_1(ctx: &mut ArmEmitterContext) {
    let curr = ctx.curr_op.expect("no current opcode");
    let u_flag = match curr.as_a32_simd() {
        OpCode32Simd::SimdRegElem(d) | OpCode32Simd::SimdRegElemLong(d) => d.simd_reg.simd.u_flag,
        _ => panic!("expected SimdRegElem opcode"),
    };
    emit_vector_by_scalar_long_op_i32(ctx, |ctx, op1, op2| ctx.ctx.multiply(op1, op2), !u_flag);
}

/// VMULL (integer, long).
pub fn emit_vmull_i(ctx: &mut ArmEmitterContext) {
    let curr = ctx.curr_op.expect("no current opcode");
    let simd_op = curr.as_a32_simd();

    match simd_op {
        OpCode32Simd::SimdRegLong(d) => {
            let u_flag = d.simd_reg.simd.u_flag;
            if d.polynomial {
                if d.simd_reg.simd.size == 0 {
                    // P8
                    emit_vector_binary_long_op_i32(
                        ctx,
                        |ctx, op1, op2| emit_polynomial_multiply(ctx, op1, op2, 8),
                        false,
                    );
                } else {
                    // P64
                    let n = get_vec_a32(ctx, (d.simd_reg.vn >> 1) as i32);
                    let m = get_vec_a32(ctx, (d.simd_reg.simd.vm >> 1) as i32);

                    let ne =
                        ctx.ctx
                            .vector_extract(OperandType::I64, n, (d.simd_reg.vn & 1) as i32);
                    let me = ctx.ctx.vector_extract(
                        OperandType::I64,
                        m,
                        (d.simd_reg.simd.vm & 1) as i32,
                    );

                    #[allow(clippy::cast_possible_wrap)]
                    let fn_addr = ctx
                        .ctx
                        .const_i64(polynomial_mult64_128 as *const () as usize as i64);
                    let res = ctx.ctx.call(fn_addr, OperandType::V128, &[ne, me]);

                    let qd = get_vec_a32(ctx, (d.simd_reg.simd.vd >> 1) as i32);
                    ctx.ctx.copy_to(qd, res);
                }
            } else {
                emit_vector_binary_long_op_i32(
                    ctx,
                    |ctx, op1, op2| ctx.ctx.multiply(op1, op2),
                    !u_flag,
                );
            }
        }
        _ => panic!("expected SimdRegLong opcode"),
    }
}

/// VPADD (vector float pairwise add).
pub fn emit_vpadd_v(ctx: &mut ArmEmitterContext) {
    // Host intrinsic emitted directly; the C# runtime CPU-feature / FastFP gate is unnecessary on this port's target host.
    emit_sse2_vector_pairwise_op_f32(ctx, Intrinsic::X86_ADDPS);
}

/// VPADD (integer pairwise add).
pub fn emit_vpadd_i(ctx: &mut ArmEmitterContext) {
    // Host intrinsic emitted directly; the C# runtime CPU-feature / FastFP gate is unnecessary on this port's target host.
    emit_ssse3_vector_pairwise_op32(ctx, &X86_PADD_INSTRUCTION);
}

/// VPADAL (pairwise add and accumulate long).
pub fn emit_vpadal(ctx: &mut ArmEmitterContext) {
    let _op = read_a32_simd(ctx);
    emit_vector_pairwise_ternary_long_op_i32(
        ctx,
        |ctx, op1, op2, op3| {
            let sum = ctx.ctx.add(op1, op2);
            ctx.ctx.add(sum, op3)
        },
        {
            let curr = ctx.curr_op.expect("no current opcode");
            let opc = match curr.as_a32_simd() {
                OpCode32Simd::Simd(d)
                | OpCode32Simd::SimdCmpZ(d)
                | OpCode32Simd::SimdSqrte(d)
                | OpCode32Simd::SimdMovn(d) => d.opc,
                _ => panic!("unexpected opcode for Vpadal"),
            };
            opc != 1
        },
    );
}

/// VPADDL (pairwise add long).
pub fn emit_vpaddl(ctx: &mut ArmEmitterContext) {
    let curr = ctx.curr_op.expect("no current opcode");
    let opc = match curr.as_a32_simd() {
        OpCode32Simd::Simd(d)
        | OpCode32Simd::SimdCmpZ(d)
        | OpCode32Simd::SimdSqrte(d)
        | OpCode32Simd::SimdMovn(d) => d.opc,
        _ => panic!("unexpected opcode for Vpaddl"),
    };
    emit_vector_pairwise_long_op_i32(ctx, |ctx, op1, op2| ctx.ctx.add(op1, op2), (opc & 1) == 0);
}

/// VPMAX (vector float pairwise max).
pub fn emit_vpmax_v(ctx: &mut ArmEmitterContext) {
    // Host intrinsic emitted directly; the C# runtime CPU-feature / FastFP gate is unnecessary on this port's target host.
    emit_sse2_vector_pairwise_op_f32(ctx, Intrinsic::X86_MAXPS);
}

/// VPMAX (integer pairwise max).
pub fn emit_vpmax_i(ctx: &mut ArmEmitterContext) {
    let op = read_a32_simd(ctx);
    // Host intrinsic emitted directly; the C# runtime CPU-feature / FastFP gate is unnecessary on this port's target host.
    if op.u_flag {
        emit_ssse3_vector_pairwise_op32(ctx, &X86_PMAXU_INSTRUCTION);
    } else {
        emit_ssse3_vector_pairwise_op32(ctx, &X86_PMAXS_INSTRUCTION);
    }
}

/// VPMIN (vector float pairwise min).
pub fn emit_vpmin_v(ctx: &mut ArmEmitterContext) {
    // Host intrinsic emitted directly; the C# runtime CPU-feature / FastFP gate is unnecessary on this port's target host.
    emit_sse2_vector_pairwise_op_f32(ctx, Intrinsic::X86_MINPS);
}

/// VPMIN (integer pairwise min).
pub fn emit_vpmin_i(ctx: &mut ArmEmitterContext) {
    let op = read_a32_simd(ctx);
    // Host intrinsic emitted directly; the C# runtime CPU-feature / FastFP gate is unnecessary on this port's target host.
    if op.u_flag {
        emit_ssse3_vector_pairwise_op32(ctx, &X86_PMINU_INSTRUCTION);
    } else {
        emit_ssse3_vector_pairwise_op32(ctx, &X86_PMINS_INSTRUCTION);
    }
}

/// VQADD (saturating add).
pub fn emit_vqadd(ctx: &mut ArmEmitterContext) {
    let op = read_a32_simd(ctx);
    emit_saturating_add_sub_binary_op(ctx, true, !op.u_flag);
}

/// VQDMULH (saturating doubling multiply, returning high half).
pub fn emit_vqdmulh(ctx: &mut ArmEmitterContext) {
    let op = read_a32_simd(ctx);
    let e_size = 8 << op.size;

    emit_vector_binary_op_i32(
        ctx,
        |ctx, mut op1, mut op2| {
            if op.size == 2 {
                op1 = ctx.ctx.sign_extend32(OperandType::I64, op1);
                op2 = ctx.ctx.sign_extend32(OperandType::I64, op2);
            }

            let res = ctx.ctx.multiply(op1, op2);
            let shift = ctx
                .ctx
                .const_typed(ctx.ctx.operand(res).ty, i64::from(e_size - 1));
            let res = ctx.ctx.shift_right_si(res, shift);
            let res = emit_sat_q(ctx, res, e_size, true, true);

            if op.size == 2 {
                ctx.ctx.convert_i64_to_i32(res)
            } else {
                res
            }
        },
        true,
    );
}

/// VQMOVN (saturating move, narrow).
pub fn emit_vqmovn(ctx: &mut ArmEmitterContext) {
    let op = read_a32_simd(ctx);
    let signed = !op.q;
    let e_size = 8 << op.size;

    emit_vector_unary_narrow_op32(
        ctx,
        |ctx, op1| emit_sat_q(ctx, op1, e_size, signed, signed),
        signed,
    );
}

/// VQMOVUN (saturating move unsigned, narrow).
pub fn emit_vqmovun(ctx: &mut ArmEmitterContext) {
    let op = read_a32_simd(ctx);
    let e_size = 8 << op.size;

    emit_vector_unary_narrow_op32(
        ctx,
        |ctx, op1| emit_sat_q(ctx, op1, e_size, true, false),
        true,
    );
}

/// VQRDMULH (saturating rounding doubling multiply, returning high half).
pub fn emit_vqrdmulh(ctx: &mut ArmEmitterContext) {
    let op = read_a32_simd(ctx);
    let e_size = 8 << op.size;

    emit_vector_binary_op_i32(
        ctx,
        |ctx, mut op1, mut op2| {
            if op.size == 2 {
                op1 = ctx.ctx.sign_extend32(OperandType::I64, op1);
                op2 = ctx.ctx.sign_extend32(OperandType::I64, op2);
            }

            let res = ctx.ctx.multiply(op1, op2);
            let round = ctx
                .ctx
                .const_typed(ctx.ctx.operand(res).ty, 1_i64 << (e_size - 2));
            let res = ctx.ctx.add(res, round);
            let shift = ctx
                .ctx
                .const_typed(ctx.ctx.operand(res).ty, i64::from(e_size - 1));
            let res = ctx.ctx.shift_right_si(res, shift);
            let res = emit_sat_q(ctx, res, e_size, true, true);

            if op.size == 2 {
                ctx.ctx.convert_i64_to_i32(res)
            } else {
                res
            }
        },
        true,
    );
}

/// VQSUB (saturating sub).
pub fn emit_vqsub(ctx: &mut ArmEmitterContext) {
    let op = read_a32_simd(ctx);
    emit_saturating_add_sub_binary_op(ctx, false, !op.u_flag);
}

/// VREV (reverse elements within larger elements).
pub fn emit_vrev(ctx: &mut ArmEmitterContext) {
    let curr = ctx.curr_op.expect("no current opcode");
    let simd_op = curr.as_a32_simd();
    let (size, opc) = match simd_op {
        OpCode32Simd::SimdRev(d) => (d.size, d.opc),
        _ => panic!("expected SimdRev opcode"),
    };

    // Host intrinsic emitted directly; the C# runtime CPU-feature / FastFP gate is unnecessary on this port's target host.
    emit_vector_unary_op_simd32(ctx, |ctx, op1| {
        match size {
            3 => {
                // Rev64
                match opc {
                    0 => {
                        let mask = x86_get_elements(
                            ctx,
                            0x0809_0a0b_0c0d_0e0f_i64,
                            0x0001_0203_0405_0607_i64,
                        );
                        ctx.ctx.add_intrinsic(Intrinsic::X86_PSHUFB, &[op1, mask])
                    }
                    1 => {
                        let mask = x86_get_elements(
                            ctx,
                            0x0908_0b0a_0d0c_0f0e_i64,
                            0x0100_0302_0504_0706_i64,
                        );
                        ctx.ctx.add_intrinsic(Intrinsic::X86_PSHUFB, &[op1, mask])
                    }
                    2 => {
                        let imm = ctx.ctx.const_i32(0b10_11_00_01);
                        ctx.ctx
                            .add_intrinsic(Intrinsic::X86_SHUFPS, &[op1, op1, imm])
                    }
                    _ => panic!("Invalid VREV Opcode + Size combo."),
                }
            }
            2 => {
                // Rev32
                match opc {
                    0 => {
                        let mask = x86_get_elements(
                            ctx,
                            0x0c0d_0e0f_0809_0a0b_i64,
                            0x0405_0607_0001_0203_i64,
                        );
                        ctx.ctx.add_intrinsic(Intrinsic::X86_PSHUFB, &[op1, mask])
                    }
                    1 => {
                        let mask = x86_get_elements(
                            ctx,
                            0x0d0c_0f0e_0908_0b0a_i64,
                            0x0504_0706_0100_0302_i64,
                        );
                        ctx.ctx.add_intrinsic(Intrinsic::X86_PSHUFB, &[op1, mask])
                    }
                    _ => panic!("Invalid VREV Opcode + Size combo."),
                }
            }
            1 => {
                // Rev16
                let mask =
                    x86_get_elements(ctx, 0x0e0f_0c0d_0a0b_0809_i64, 0x0607_0405_0203_0001_i64);
                ctx.ctx.add_intrinsic(Intrinsic::X86_PSHUFB, &[op1, mask])
            }
            _ => panic!("Invalid VREV Opcode + Size combo."),
        }
    });
}

/// VRECPE (reciprocal estimate).
pub fn emit_vrecpe(ctx: &mut ArmEmitterContext) {
    let op = read_a32_simd(ctx);

    if op.f {
        let size_f = op.size & 1;
        if size_f == 0 {
            // Host intrinsic emitted directly; the C# runtime CPU-feature / FastFP gate is unnecessary on this port's target host.
            emit_vector_unary_op_simd32(ctx, |ctx, m| {
                ctx.ctx.add_intrinsic(Intrinsic::X86_RCPPS, &[m])
            });
        } else {
            emit_vector_unary_op_f32(ctx, |ctx, op1| {
                emit_soft_float_call(ctx, "FPRecipEstimateFpscr", &[op1], 0)
            });
        }
    } else {
        // Integer VRECPE: `UnsignedRecipEstimate` per 32-bit element -- a pure,
        // context-free table lookup called via the managed-call mechanism.
        // (Upstream Ryujinx leaves this as `NotImplementedException`.)
        emit_vector_unary_op_i32(
            ctx,
            |ctx, m| {
                let arg = ctx.ctx.zero_extend32(OperandType::I64, m);
                let addr =
                    i64::try_from(super::soft_float::unsigned_recip_estimate as *const () as usize)
                        .unwrap_or(0);
                let fn_addr = ctx.ctx.const_i64(addr);
                let res = ctx.ctx.call(fn_addr, OperandType::I64, &[arg]);
                ctx.ctx.convert_i64_to_i32(res)
            },
            false,
        );
    }
}

/// VRECPS (reciprocal step).
pub fn emit_vrecps(ctx: &mut ArmEmitterContext) {
    let op = read_a32_simd(ctx);
    let single = (op.size & 1) == 0;

    // Host intrinsic emitted directly; the C# runtime CPU-feature / FastFP gate is unnecessary on this port's target host.
    // (2 - (n*m))
    emit_vector_binary_op_simd32(
        ctx,
        |ctx, n, m| {
            if single {
                let mask_two = x86_get_all_elements_f32(ctx, 2_f32);
                let res = ctx.ctx.add_intrinsic(Intrinsic::X86_MULPS, &[n, m]);
                ctx.ctx
                    .add_intrinsic(Intrinsic::X86_SUBPS, &[mask_two, res])
            } else {
                let mask_two = x86_get_all_elements_f64(ctx, 2_f64);
                let res = ctx.ctx.add_intrinsic(Intrinsic::X86_MULPD, &[n, m]);
                ctx.ctx
                    .add_intrinsic(Intrinsic::X86_SUBPD, &[mask_two, res])
            }
        },
        -1,
    );
}

/// VRHADD (rounding halving add).
pub fn emit_vrhadd(ctx: &mut ArmEmitterContext) {
    let op = read_a32_simd(ctx);

    emit_vector_binary_op_i32(
        ctx,
        |ctx, mut op1, mut op2| {
            if op.size == 2 {
                if op.u_flag {
                    op1 = ctx.ctx.zero_extend32(OperandType::I64, op1);
                    op2 = ctx.ctx.zero_extend32(OperandType::I64, op2);
                } else {
                    op1 = ctx.ctx.sign_extend32(OperandType::I64, op1);
                    op2 = ctx.ctx.sign_extend32(OperandType::I64, op2);
                }
            }

            let one = ctx.ctx.const_typed(ctx.ctx.operand(op1).ty, 1);
            let sum = ctx.ctx.add(op1, op2);
            let sum = ctx.ctx.add(sum, one);
            let res = if op.u_flag {
                ctx.ctx.shift_right_ui(sum, one)
            } else {
                ctx.ctx.shift_right_si(sum, one)
            };

            if op.size == 2 {
                ctx.ctx.convert_i64_to_i32(res)
            } else {
                res
            }
        },
        !op.u_flag,
    );
}

/// VRSQRTE (reciprocal square root estimate).
pub fn emit_vrsqrte(ctx: &mut ArmEmitterContext) {
    let op = read_a32_simd(ctx);

    if op.f {
        let size_f = op.size & 1;
        if size_f == 0 {
            // Host intrinsic emitted directly; the C# runtime CPU-feature / FastFP gate is unnecessary on this port's target host.
            emit_vector_unary_op_simd32(ctx, |ctx, m| {
                ctx.ctx.add_intrinsic(Intrinsic::X86_RSQRTPS, &[m])
            });
        } else {
            emit_vector_unary_op_f32(ctx, |ctx, op1| {
                emit_soft_float_call(ctx, "FPRSqrtEstimateFpscr", &[op1], 0)
            });
        }
    } else {
        // Integer VRSQRTE: `UnsignedRSqrtEstimate` per 32-bit element -- a pure,
        // context-free table lookup called via the managed-call mechanism.
        // (Upstream Ryujinx leaves this as `NotImplementedException`.)
        emit_vector_unary_op_i32(
            ctx,
            |ctx, m| {
                let arg = ctx.ctx.zero_extend32(OperandType::I64, m);
                let addr =
                    i64::try_from(super::soft_float::unsigned_rsqrt_estimate as *const () as usize)
                        .unwrap_or(0);
                let fn_addr = ctx.ctx.const_i64(addr);
                let res = ctx.ctx.call(fn_addr, OperandType::I64, &[arg]);
                ctx.ctx.convert_i64_to_i32(res)
            },
            false,
        );
    }
}

/// VRSQRTS (reciprocal square root step).
pub fn emit_vrsqrts(ctx: &mut ArmEmitterContext) {
    let op = read_a32_simd(ctx);
    let single = (op.size & 1) == 0;

    // Host intrinsic emitted directly; the C# runtime CPU-feature / FastFP gate is unnecessary on this port's target host.
    // (3 - (n*m)) / 2
    emit_vector_binary_op_simd32(
        ctx,
        |ctx, n, m| {
            if single {
                let mask_half = x86_get_all_elements_f32(ctx, 0.5_f32);
                let mask_three = x86_get_all_elements_f32(ctx, 3_f32);
                let res = ctx.ctx.add_intrinsic(Intrinsic::X86_MULPS, &[n, m]);
                let res = ctx
                    .ctx
                    .add_intrinsic(Intrinsic::X86_SUBPS, &[mask_three, res]);
                ctx.ctx
                    .add_intrinsic(Intrinsic::X86_MULPS, &[mask_half, res])
            } else {
                let mask_half = x86_get_all_elements_f64(ctx, 0.5_f64);
                let mask_three = x86_get_all_elements_f64(ctx, 3_f64);
                let res = ctx.ctx.add_intrinsic(Intrinsic::X86_MULPD, &[n, m]);
                let res = ctx
                    .ctx
                    .add_intrinsic(Intrinsic::X86_SUBPD, &[mask_three, res]);
                ctx.ctx
                    .add_intrinsic(Intrinsic::X86_MULPD, &[mask_half, res])
            }
        },
        -1,
    );
}

/// VSEL (conditional select).
pub fn emit_vsel(ctx: &mut ArmEmitterContext) {
    let curr = ctx.curr_op.expect("no current opcode");
    let simd_op = curr.as_a32_simd();
    let cc = match simd_op {
        OpCode32Simd::SimdSel(d) => d.cc,
        _ => panic!("expected SimdSel opcode"),
    };

    let condition = match cc {
        SimdSelMode::Eq => get_cond_true(ctx, Condition::Eq),
        SimdSelMode::Ge => get_cond_true(ctx, Condition::Ge),
        SimdSelMode::Gt => get_cond_true(ctx, Condition::Gt),
        SimdSelMode::Vs => get_cond_true(ctx, Condition::Vs),
    };

    emit_scalar_binary_op_i32(ctx, |ctx, op1, op2| {
        ctx.ctx.conditional_select(condition, op1, op2)
    });
}

/// VSQRT (scalar float square root).
pub fn emit_vsqrt_s(ctx: &mut ArmEmitterContext) {
    // Host intrinsic emitted directly; the C# runtime CPU-feature / FastFP gate is unnecessary on this port's target host.
    emit_scalar_unary_op_f32_intrinsic(ctx, Intrinsic::X86_SQRTSS, Intrinsic::X86_SQRTSD);
}

/// VSUB (scalar float subtract).
pub fn emit_vsub_s(ctx: &mut ArmEmitterContext) {
    // Host intrinsic emitted directly; the C# runtime CPU-feature / FastFP gate is unnecessary on this port's target host.
    emit_scalar_binary_op_f32_intrinsic(ctx, Intrinsic::X86_SUBSS, Intrinsic::X86_SUBSD);
}

/// VSUB (vector float subtract).
pub fn emit_vsub_v(ctx: &mut ArmEmitterContext) {
    // Host intrinsic emitted directly; the C# runtime CPU-feature / FastFP gate is unnecessary on this port's target host.
    emit_vector_binary_op_f32_intrinsic(ctx, Intrinsic::X86_SUBPS, Intrinsic::X86_SUBPD);
}

/// VSUB (integer subtract).
pub fn emit_vsub_i(ctx: &mut ArmEmitterContext) {
    let op = read_a32_simd(ctx);
    // Host intrinsic emitted directly; the C# runtime CPU-feature / FastFP gate is unnecessary on this port's target host.
    emit_vector_binary_op_simd32(
        ctx,
        |ctx, op1, op2| {
            ctx.ctx
                .add_intrinsic(X86_PSUB_INSTRUCTION[op.size as usize], &[op1, op2])
        },
        -1,
    );
}

/// VSUBL (integer subtract long).
pub fn emit_vsubl_i(ctx: &mut ArmEmitterContext) {
    let curr = ctx.curr_op.expect("no current opcode");
    let u_flag = match curr.as_a32_simd() {
        OpCode32Simd::SimdRegLong(d) => d.simd_reg.simd.u_flag,
        _ => panic!("expected SimdRegLong opcode"),
    };
    emit_vector_binary_long_op_i32(ctx, |ctx, op1, op2| ctx.ctx.subtract(op1, op2), !u_flag);
}

/// VSUBW (integer subtract wide).
pub fn emit_vsubw_i(ctx: &mut ArmEmitterContext) {
    let curr = ctx.curr_op.expect("no current opcode");
    let u_flag = match curr.as_a32_simd() {
        OpCode32Simd::SimdReg(d) | OpCode32Simd::SimdBinary(d) | OpCode32Simd::SimdRegWide(d) => {
            d.simd.u_flag
        }
        _ => panic!("expected SimdRegWide opcode"),
    };
    emit_vector_binary_wide_op_i32(ctx, |ctx, op1, op2| ctx.ctx.subtract(op1, op2), !u_flag);
}
