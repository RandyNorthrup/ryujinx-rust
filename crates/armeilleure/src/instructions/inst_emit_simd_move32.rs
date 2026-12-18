// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! A32 SIMD move/shuffle operations.
//!
//! Ported from `InstEmitSimdMove32.cs`.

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
    clippy::match_same_arms
)]

use crate::decoders::{OpCode32Simd, RegisterSize};
use crate::intermediate_repr::{Intrinsic, OperandId, OperandType};
use crate::translation::ArmEmitterContext;

use super::inst_emit_helper::{get_int_a32, get_vec_a32, set_int_a32};
use super::inst_emit_simd_helper::{
    EVEN_MASKS, ODD_MASKS, X86_PUNPCKH_INSTRUCTION, X86_PUNPCKL_INSTRUCTION, emit_vector_insert,
    x86_get_all_elements_i64, x86_get_scalar_i64,
};
use super::inst_emit_simd_helper32::{
    emit_double_word_insert, emit_move_double_word_to_side, emit_vector_extract_32,
    emit_vector_imm_unary_op32, emit_vector_unary_op_simd32, extract_scalar,
    get_quadword_and_subindex, insert_scalar, read_a32_simd,
};

// =========================================================================
// Masks (same as A64 InstEmitSimdMove for uzp)
// =========================================================================

static MASKS_E0_UZP: [i64; 2] = [
    13 << 56 | 9 << 48 | 5 << 40 | 1 << 32 | 12 << 24 | 8 << 16 | 4 << 8,
    11 << 56 | 10 << 48 | 3 << 40 | 2 << 32 | 9 << 24 | 8 << 16 | 1 << 8,
];

static MASKS_E1_UZP: [i64; 2] = [
    15 << 56 | 11 << 48 | 7 << 40 | 3 << 32 | 14 << 24 | 10 << 16 | 6 << 8 | 2,
    15 << 56 | 14 << 48 | 7 << 40 | 6 << 32 | 13 << 24 | 12 << 16 | 5 << 8 | 4,
];

// =========================================================================
// Public emitters
// =========================================================================

pub fn emit_vmov_i(ctx: &mut ArmEmitterContext) {
    emit_vector_imm_unary_op32(ctx, |_ctx, op1| op1);
}

pub fn emit_vmvn_i(ctx: &mut ArmEmitterContext) {
    // Host intrinsic emitted directly; the C# runtime CPU-feature / FastFP gate is unnecessary on this port's target host.
    emit_vector_unary_op_simd32(ctx, |ctx, op1| {
        let mask = x86_get_all_elements_i64(ctx, -1);
        ctx.ctx.add_intrinsic(Intrinsic::X86_PANDN, &[op1, mask])
    });
}

pub fn emit_vmvn_ii(ctx: &mut ArmEmitterContext) {
    emit_vector_imm_unary_op32(ctx, |ctx, op1| ctx.ctx.bitwise_not(op1));
}

pub fn emit_vmov_gs(ctx: &mut ArmEmitterContext) {
    let curr = ctx.curr_op.expect("no current opcode");
    let simd_op = curr.as_a32_simd();
    let (vn, rt, op) = match simd_op {
        OpCode32Simd::SimdMovGp(d) => (d.vn, d.rt, d.op),
        _ => panic!("expected SimdMovGp opcode"),
    };

    let vec = get_vec_a32(ctx, (vn >> 2) as i32);
    if op == 1 {
        // To general purpose.
        let value = ctx
            .ctx
            .vector_extract(OperandType::I32, vec, (vn & 3) as i32);
        set_int_a32(ctx, rt as i32, value);
    } else {
        // From general purpose.
        let value = get_int_a32(ctx, rt as i32);
        let insert = ctx.ctx.vector_insert(vec, value, (vn & 3) as i32);
        ctx.ctx.copy_to(vec, insert);
    }
}

pub fn emit_vmov_g1(ctx: &mut ArmEmitterContext) {
    let curr = ctx.curr_op.expect("no current opcode");
    let simd_op = curr.as_a32_simd();
    let (vd, rt, op, u_flag, size, index) = match simd_op {
        OpCode32Simd::SimdMovGpElem(d) => (d.vd, d.rt, d.op, d.u_flag, d.size, d.index),
        _ => panic!("expected SimdMovGpElem opcode"),
    };

    let adj_index = (index + ((vd & 1) << (3 - size))) as i32;
    if op == 1 {
        // To general purpose.
        let value = emit_vector_extract_32(ctx, (vd >> 1) as i32, adj_index, size, !u_flag);
        set_int_a32(ctx, rt as i32, value);
    } else {
        // From general purpose.
        let vec = get_vec_a32(ctx, (vd >> 1) as i32);
        let value = get_int_a32(ctx, rt as i32);
        let insert = emit_vector_insert(ctx, vec, value, adj_index as u32, size);
        ctx.ctx.copy_to(vec, insert);
    }
}

pub fn emit_vmov_g2(ctx: &mut ArmEmitterContext) {
    let curr = ctx.curr_op.expect("no current opcode");
    let simd_op = curr.as_a32_simd();
    let (vm, rt, rt2, op) = match simd_op {
        OpCode32Simd::SimdMovGpDouble(d) => (d.vm, d.rt, d.rt2, d.op),
        _ => panic!("expected SimdMovGpDouble opcode"),
    };

    let vec = get_vec_a32(ctx, (vm >> 2) as i32);
    let vm1 = vm + 1;
    let same_owner_vec = (vm >> 2) == (vm1 >> 2);
    let vec2 = if same_owner_vec {
        vec
    } else {
        get_vec_a32(ctx, (vm1 >> 2) as i32)
    };

    if op == 1 {
        // To general purpose.
        let low_value = ctx
            .ctx
            .vector_extract(OperandType::I32, vec, (vm & 3) as i32);
        set_int_a32(ctx, rt as i32, low_value);

        let high_value = ctx
            .ctx
            .vector_extract(OperandType::I32, vec2, (vm1 & 3) as i32);
        set_int_a32(ctx, rt2 as i32, high_value);
    } else {
        // From general purpose.
        let low_value = get_int_a32(ctx, rt as i32);
        let result_vec = ctx.ctx.vector_insert(vec, low_value, (vm & 3) as i32);

        let high_value = get_int_a32(ctx, rt2 as i32);

        if same_owner_vec {
            let final_vec = ctx
                .ctx
                .vector_insert(result_vec, high_value, (vm1 & 3) as i32);
            ctx.ctx.copy_to(vec, final_vec);
        } else {
            ctx.ctx.copy_to(vec, result_vec);
            let insert2 = ctx.ctx.vector_insert(vec2, high_value, (vm1 & 3) as i32);
            ctx.ctx.copy_to(vec2, insert2);
        }
    }
}

pub fn emit_vmov_gd(ctx: &mut ArmEmitterContext) {
    let curr = ctx.curr_op.expect("no current opcode");
    let simd_op = curr.as_a32_simd();
    let (vm, rt, rt2, op) = match simd_op {
        OpCode32Simd::SimdMovGpDouble(d) => (d.vm, d.rt, d.rt2, d.op),
        _ => panic!("expected SimdMovGpDouble opcode"),
    };

    let vec = get_vec_a32(ctx, (vm >> 1) as i32);
    if op == 1 {
        // To general purpose.
        let value = ctx
            .ctx
            .vector_extract(OperandType::I64, vec, (vm & 1) as i32);
        let lo = ctx.ctx.convert_i64_to_i32(value);
        set_int_a32(ctx, rt as i32, lo);

        let c32 = ctx.ctx.const_i32(32);
        let shifted = ctx.ctx.shift_right_ui(value, c32);
        let hi = ctx.ctx.convert_i64_to_i32(shifted);
        set_int_a32(ctx, rt2 as i32, hi);
    } else {
        // From general purpose.
        let low_value = get_int_a32(ctx, rt as i32);
        let high_value = get_int_a32(ctx, rt2 as i32);

        let zext_lo = ctx.ctx.zero_extend32(OperandType::I64, low_value);
        let zext_hi = ctx.ctx.zero_extend32(OperandType::I64, high_value);
        let c32 = ctx.ctx.const_i32(32);
        let shifted_hi = ctx.ctx.shift_left(zext_hi, c32);
        let value = ctx.ctx.bitwise_or(zext_lo, shifted_hi);

        let insert = ctx.ctx.vector_insert(vec, value, (vm & 1) as i32);
        ctx.ctx.copy_to(vec, insert);
    }
}

pub fn emit_vmovl(ctx: &mut ArmEmitterContext) {
    let curr = ctx.curr_op.expect("no current opcode");
    let simd_op = curr.as_a32_simd();
    let (vd, vm, size, u_flag, register_size) = match simd_op {
        OpCode32Simd::SimdLong(d) => (d.vd, d.vm, d.size, d.u_flag, d.register_size),
        _ => panic!("expected SimdLong opcode"),
    };

    let (qm, sub_d) = get_quadword_and_subindex(vm, register_size);
    let im = sub_d << (3 - size as i32);
    let bytes = match register_size {
        RegisterSize::Int32 => 4,
        RegisterSize::Int64 | RegisterSize::Simd64 => 8,
        RegisterSize::Simd128 => 16,
    };
    let elems = bytes >> size;

    let mut res = ctx.ctx.vector_zero();

    for index in 0..elems {
        let mut me = emit_vector_extract_32(ctx, qm, im + index, size, !u_flag);

        if size == 2 {
            if u_flag {
                me = ctx.ctx.zero_extend32(OperandType::I64, me);
            } else {
                me = ctx.ctx.sign_extend32(OperandType::I64, me);
            }
        }

        res = emit_vector_insert(ctx, res, me, index as u32, size + 1);
    }

    let qd = (vd >> 1) as i32;
    let d = get_vec_a32(ctx, qd);
    ctx.ctx.copy_to(d, res);
}

pub fn emit_vswp(ctx: &mut ArmEmitterContext) {
    let op = read_a32_simd(ctx);

    if op.q {
        let d = get_vec_a32(ctx, op.qd);
        let m = get_vec_a32(ctx, op.qm);
        let temp = ctx.ctx.copy(d);
        ctx.ctx.copy_to(d, m);
        ctx.ctx.copy_to(m, temp);
    } else {
        let temp = extract_scalar(ctx, OperandType::I64, op.vd);

        let m_val = extract_scalar(ctx, OperandType::I64, op.vm);
        insert_scalar(ctx, op.vd, m_val);
        insert_scalar(ctx, op.vm, temp);
    }
}

pub fn emit_vtbl(ctx: &mut ArmEmitterContext) {
    let curr = ctx.curr_op.expect("no current opcode");
    let simd_op = curr.as_a32_simd();

    let (vd, vm, vn, qd, _qm, _id, _im, opc, length, register_size) = match simd_op {
        OpCode32Simd::SimdTbl(d) => {
            let s = &d.simd_reg.simd;
            let qd = (s.vd >> 1) as i32;
            let qm = (s.vm >> 1) as i32;
            let id = ((s.vd & 1) as i32) << (3 - s.size);
            let im = ((s.vm & 1) as i32) << (3 - s.size);
            (
                s.vd,
                s.vm,
                d.simd_reg.vn,
                qd,
                qm,
                id,
                im,
                s.opc,
                d.length,
                s.register_size,
            )
        }
        _ => panic!("expected SimdTbl opcode"),
    };

    let extension = opc == 1;
    let length = (length + 1) as i32;

    // Host intrinsic emitted directly; the C# runtime CPU-feature / FastFP gate is unnecessary on this port's target host.
    // SSE path using PSHUFB
    {
        let d = get_vec_a32(ctx, qd);
        let (qm_idx, _) = get_quadword_and_subindex(vm, register_size);
        let m_raw = get_vec_a32(ctx, qm_idx);
        let m = emit_move_double_word_to_side(ctx, m_raw, vm, 0);

        let mask = x86_get_all_elements_i64(ctx, 0x0707_0707_0707_0707_i64);

        // Fast path for single register table.
        let (qn_idx, _) = get_quadword_and_subindex(vn, register_size);
        let n_raw = get_vec_a32(ctx, qn_idx);
        let n = emit_move_double_word_to_side(ctx, n_raw, vn, 0);

        let m_mask = ctx.ctx.add_intrinsic(Intrinsic::X86_PCMPGTB, &[m, mask]);
        let m_mask = ctx.ctx.add_intrinsic(Intrinsic::X86_POR, &[m_mask, m]);

        let mut res = ctx.ctx.add_intrinsic(Intrinsic::X86_PSHUFB, &[n, m_mask]);

        for index in 1..length {
            let new_vn = ((vn as i32 + index) & 0x1F) as u32;
            let (qn_i, _) = get_quadword_and_subindex(new_vn, register_size);
            let ni_raw = get_vec_a32(ctx, qn_i);
            let ni = emit_move_double_word_to_side(ctx, ni_raw, new_vn, 0);

            let idx_mask =
                x86_get_all_elements_i64(ctx, 0x0808_0808_0808_0808_i64 * i64::from(index));

            let m_sub_mask = ctx.ctx.add_intrinsic(Intrinsic::X86_PSUBB, &[m, idx_mask]);

            let m_mask2 = ctx
                .ctx
                .add_intrinsic(Intrinsic::X86_PCMPGTB, &[m_sub_mask, mask]);
            let m_mask2 = ctx
                .ctx
                .add_intrinsic(Intrinsic::X86_POR, &[m_mask2, m_sub_mask]);

            let res2 = ctx.ctx.add_intrinsic(Intrinsic::X86_PSHUFB, &[ni, m_mask2]);

            res = ctx.ctx.add_intrinsic(Intrinsic::X86_POR, &[res, res2]);
        }

        if extension {
            let idx_mask = x86_get_all_elements_i64(
                ctx,
                0x0808_0808_0808_0808_i64 * i64::from(length) - 0x0101_0101_0101_0101_i64,
            );
            let zero_mask = ctx.ctx.vector_zero();

            let m_pos_mask = ctx
                .ctx
                .add_intrinsic(Intrinsic::X86_PCMPGTB, &[m, idx_mask]);
            let m_neg_mask = ctx
                .ctx
                .add_intrinsic(Intrinsic::X86_PCMPGTB, &[zero_mask, m]);

            let m_combined = ctx
                .ctx
                .add_intrinsic(Intrinsic::X86_POR, &[m_pos_mask, m_neg_mask]);

            let d_side = emit_move_double_word_to_side(ctx, d, vd, 0);
            let d_mask = ctx
                .ctx
                .add_intrinsic(Intrinsic::X86_PAND, &[d_side, m_combined]);

            res = ctx.ctx.add_intrinsic(Intrinsic::X86_POR, &[res, d_mask]);
        }

        let res = emit_move_double_word_to_side(ctx, res, 0, vd);
        let res = emit_double_word_insert(ctx, d, res, vd);

        let d = get_vec_a32(ctx, qd);
        ctx.ctx.copy_to(d, res);
    }
}

pub fn emit_vtrn(ctx: &mut ArmEmitterContext) {
    let _op = read_a32_simd(ctx);

    // Host intrinsic emitted directly; the C# runtime CPU-feature / FastFP gate is unnecessary on this port's target host.
    emit_vector_shuffle_op_simd32(ctx, |ctx, m, d, op_ref| {
        let (mut d, mut m) = (d, m);
        if op_ref.size < 3 {
            let mask_e0 = EVEN_MASKS[op_ref.size as usize];
            let mask_e1 = ODD_MASKS[op_ref.size as usize];

            let scalar = x86_get_scalar_i64(ctx, mask_e0);
            let c_e1 = ctx.ctx.const_i64(mask_e1);
            let mask = emit_vector_insert(ctx, scalar, c_e1, 1, 3);

            d = ctx.ctx.add_intrinsic(Intrinsic::X86_PSHUFB, &[d, mask]);
            m = ctx.ctx.add_intrinsic(Intrinsic::X86_PSHUFB, &[m, mask]);
        }

        let res_d = ctx
            .ctx
            .add_intrinsic(X86_PUNPCKL_INSTRUCTION[op_ref.size as usize], &[d, m]);
        let res_m = ctx
            .ctx
            .add_intrinsic(X86_PUNPCKH_INSTRUCTION[op_ref.size as usize], &[d, m]);

        (res_m, res_d)
    });
}

pub fn emit_vzip(ctx: &mut ArmEmitterContext) {
    let _op = read_a32_simd(ctx);

    // Host intrinsic emitted directly; the C# runtime CPU-feature / FastFP gate is unnecessary on this port's target host.
    emit_vector_shuffle_op_simd32(ctx, |ctx, m, d, op_ref| {
        if op_ref.register_size == RegisterSize::Simd128 {
            let res_d = ctx
                .ctx
                .add_intrinsic(X86_PUNPCKL_INSTRUCTION[op_ref.size as usize], &[d, m]);
            let res_m = ctx
                .ctx
                .add_intrinsic(X86_PUNPCKH_INSTRUCTION[op_ref.size as usize], &[d, m]);
            (res_m, res_d)
        } else {
            let res = ctx
                .ctx
                .add_intrinsic(X86_PUNPCKL_INSTRUCTION[op_ref.size as usize], &[d, m]);
            let zero = ctx.ctx.vector_zero();
            let res_d = ctx
                .ctx
                .add_intrinsic(Intrinsic::X86_PUNPCKLQDQ, &[res, zero]);
            let res_m = ctx
                .ctx
                .add_intrinsic(Intrinsic::X86_PUNPCKHQDQ, &[res, zero]);
            (res_m, res_d)
        }
    });
}

pub fn emit_vuzp(ctx: &mut ArmEmitterContext) {
    let _op = read_a32_simd(ctx);

    // Host intrinsic emitted directly; the C# runtime CPU-feature / FastFP gate is unnecessary on this port's target host.
    emit_vector_shuffle_op_simd32(ctx, |ctx, m, d, op_ref| {
        if op_ref.register_size == RegisterSize::Simd128 {
            let (mut d, mut m) = (d, m);

            if op_ref.size < 3 {
                let mask_e0 = EVEN_MASKS[op_ref.size as usize];
                let mask_e1 = ODD_MASKS[op_ref.size as usize];

                let scalar = x86_get_scalar_i64(ctx, mask_e0);
                let c_e1 = ctx.ctx.const_i64(mask_e1);
                let mask = emit_vector_insert(ctx, scalar, c_e1, 1, 3);

                d = ctx.ctx.add_intrinsic(Intrinsic::X86_PSHUFB, &[d, mask]);
                m = ctx.ctx.add_intrinsic(Intrinsic::X86_PSHUFB, &[m, mask]);
            }

            let res_d = ctx.ctx.add_intrinsic(Intrinsic::X86_PUNPCKLQDQ, &[d, m]);
            let res_m = ctx.ctx.add_intrinsic(Intrinsic::X86_PUNPCKHQDQ, &[d, m]);

            (res_m, res_d)
        } else {
            let punpckl_inst = X86_PUNPCKL_INSTRUCTION[op_ref.size as usize];
            let res = ctx.ctx.add_intrinsic(punpckl_inst, &[d, m]);

            let res = if op_ref.size < 2 {
                let mask_e0 = MASKS_E0_UZP[op_ref.size as usize];
                let mask_e1 = MASKS_E1_UZP[op_ref.size as usize];

                let scalar = x86_get_scalar_i64(ctx, mask_e0);
                let c_e1 = ctx.ctx.const_i64(mask_e1);
                let mask = emit_vector_insert(ctx, scalar, c_e1, 1, 3);

                ctx.ctx.add_intrinsic(Intrinsic::X86_PSHUFB, &[res, mask])
            } else {
                res
            };

            let zero = ctx.ctx.vector_zero();
            let res_d = ctx
                .ctx
                .add_intrinsic(Intrinsic::X86_PUNPCKLQDQ, &[res, zero]);
            let res_m = ctx
                .ctx
                .add_intrinsic(Intrinsic::X86_PUNPCKHQDQ, &[res, zero]);

            (res_m, res_d)
        }
    });
}

// =========================================================================
// Private helpers
// =========================================================================

/// Emit a vector shuffle operation with doubleword handling.
///
/// The `shuffle_func` receives `(m, d)` and returns `(resM, resD)`.
fn emit_vector_shuffle_op_simd32(
    ctx: &mut ArmEmitterContext,
    shuffle_func: impl FnOnce(
        &mut ArmEmitterContext,
        OperandId,
        OperandId,
        &ShuffleOp,
    ) -> (OperandId, OperandId),
) {
    let op = read_a32_simd(ctx);

    let initial_m = get_vec_a32(ctx, op.qm);
    let initial_d = get_vec_a32(ctx, op.qd);

    let mut m = initial_m;
    let mut d = initial_d;

    if !op.q {
        // Move relevant doubleword to side 0 for consistency.
        m = emit_move_double_word_to_side(ctx, m, op.vm, 0);
        d = emit_move_double_word_to_side(ctx, d, op.vd, 0);
    }

    let shuffle_info = ShuffleOp {
        size: op.size,
        register_size: op.register_size,
    };
    let (mut res_m, mut res_d) = shuffle_func(ctx, m, d, &shuffle_info);

    let overlap = op.qm == op.qd;

    if !op.q {
        // Register insert.
        let m_side = emit_move_double_word_to_side(ctx, res_m, 0, op.vm);
        res_m = emit_double_word_insert(ctx, initial_m, m_side, op.vm);

        let d_target = if overlap { res_m } else { initial_d };
        let d_side = emit_move_double_word_to_side(ctx, res_d, 0, op.vd);
        res_d = emit_double_word_insert(ctx, d_target, d_side, op.vd);
    }

    if !overlap {
        let m_reg = get_vec_a32(ctx, op.qm);
        ctx.ctx.copy_to(m_reg, res_m);
    }

    let d_reg = get_vec_a32(ctx, op.qd);
    ctx.ctx.copy_to(d_reg, res_d);
}

/// Shuffle operation details for the shuffle callback.
struct ShuffleOp {
    size: u32,
    register_size: RegisterSize,
}
