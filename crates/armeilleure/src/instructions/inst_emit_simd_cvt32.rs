// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! A32 SIMD convert operations.
//!
//! Ported from `InstEmitSimdCvt32.cs`.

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

use crate::decoders::{OpCode32Simd, RegisterSize};
use crate::intermediate_repr::{Intrinsic, OperandId, OperandType};
use crate::translation::ArmEmitterContext;

use super::inst_emit_helper::get_vec_a32;
use super::inst_emit_simd_cvt::emit_sse2_cvt_double_to_int64_op_f;
use super::inst_emit_simd_helper::{
    emit_round_by_rmode, emit_round_math_call, emit_sse41_round_to_nearest_with_ties_to_away_op_f,
    fp_rounding_mode, midpoint_rounding, x86_get_all_elements_i32, x86_get_all_elements_i64,
    x86_get_round_control, x86_get_scalar_i32, x86_get_scalar_i64,
};
use super::inst_emit_simd_helper32::{
    emit_scalar_unary_op_f32, emit_scalar_unary_op_simd32, emit_swap_scalar,
    emit_vector_unary_op_f32, emit_vector_unary_op_i32, emit_vector_unary_op_simd32,
    extract_scalar, extract_scalar16, insert_scalar, insert_scalar16, read_a32_simd,
    read_a32_simd_s,
};
use super::inst_emit_simd_helper32_arm64::CmpCondition;
use super::soft_fallback::{sat_f32_to_s32, sat_f32_to_u32, sat_f64_to_s32, sat_f64_to_u32};

// =========================================================================
// Private helpers
// =========================================================================

/// Flip Vd bits for single/double register mapping.
fn flip_vd_bits(vd: u32, low_bit: bool) -> u32 {
    if low_bit {
        // Move the low bit to the top.
        ((vd & 1) << 4) | (vd >> 1)
    } else {
        // Move the high bit to the bottom.
        ((vd & 0xF) << 1) | (vd >> 4)
    }
}

/// Emit a saturate-float-to-int call.
fn emit_saturate_float_to_int(
    ctx: &mut ArmEmitterContext,
    op1: OperandId,
    unsigned: bool,
) -> OperandId {
    let ty = ctx.ctx.operand(op1).ty;

    #[allow(clippy::cast_possible_wrap)]
    let fn_addr = match (ty, unsigned) {
        (OperandType::FP32, false) => ctx
            .ctx
            .const_i64(sat_f32_to_s32 as *const () as usize as i64),
        (OperandType::FP32, true) => ctx
            .ctx
            .const_i64(sat_f32_to_u32 as *const () as usize as i64),
        (OperandType::FP64, false) => ctx
            .ctx
            .const_i64(sat_f64_to_s32 as *const () as usize as i64),
        (OperandType::FP64, true) => ctx
            .ctx
            .const_i64(sat_f64_to_u32 as *const () as usize as i64),
        _ => panic!("emit_saturate_float_to_int: invalid operand type {ty:?}"),
    };

    ctx.ctx.call(fn_addr, OperandType::I32, &[op1])
}

/// Emit FP conversion from integer to float.
fn emit_fp_convert(
    ctx: &mut ArmEmitterContext,
    value: OperandId,
    ty: OperandType,
    signed: bool,
) -> OperandId {
    if signed {
        ctx.ctx.convert_to_fp(ty, value)
    } else {
        ctx.ctx.convert_to_fp_ui(ty, value)
    }
}

// =========================================================================
// Public emitters
// =========================================================================

/// VCVT (vector integer/float conversion).
pub fn emit_vcvt_v(ctx: &mut ArmEmitterContext) {
    let curr = ctx.curr_op.expect("no current opcode");
    let simd_op = curr.as_a32_simd();
    let (opc, size) = match simd_op {
        OpCode32Simd::Simd(d) | OpCode32Simd::SimdCmpZ(d) => (d.opc, d.size),
        OpCode32Simd::SimdCvtFFixed(d) => (d.simd.opc, d.simd.size),
        _ => panic!("unexpected opcode variant for Vcvt_V"),
    };

    let unsigned = (opc & 1) != 0;
    let to_integer = (opc & 2) != 0;
    let _float_size = if size == 2 {
        OperandType::FP32
    } else {
        OperandType::FP64
    };

    if to_integer {
        // Host intrinsic emitted directly; the C# runtime CPU-feature / FastFP gate is unnecessary on this port's target host.
        emit_sse41_convert_vector32(ctx, fp_rounding_mode::TOWARDS_ZERO, !unsigned);
    } else {
        // Host intrinsic emitted directly; the C# runtime CPU-feature / FastFP gate is unnecessary on this port's target host.
        emit_vector_unary_op_simd32(ctx, |ctx, n| {
            if unsigned {
                let mask = x86_get_all_elements_i32(ctx, 0x4780_0000);
                let c16 = ctx.ctx.const_i32(16);

                let res = ctx.ctx.add_intrinsic(Intrinsic::X86_PSRLD, &[n, c16]);
                let res = ctx.ctx.add_intrinsic(Intrinsic::X86_CVTDQ2PS, &[res]);
                let res = ctx.ctx.add_intrinsic(Intrinsic::X86_MULPS, &[res, mask]);

                let res2 = ctx.ctx.add_intrinsic(Intrinsic::X86_PSLLD, &[n, c16]);
                let c16_2 = ctx.ctx.const_i32(16);
                let res2 = ctx.ctx.add_intrinsic(Intrinsic::X86_PSRLD, &[res2, c16_2]);
                let res2 = ctx.ctx.add_intrinsic(Intrinsic::X86_CVTDQ2PS, &[res2]);

                ctx.ctx.add_intrinsic(Intrinsic::X86_ADDPS, &[res, res2])
            } else {
                ctx.ctx.add_intrinsic(Intrinsic::X86_CVTDQ2PS, &[n])
            }
        });
    }
}

/// VCVT (vector float/fixed conversion).
pub fn emit_vcvt_v_fixed(ctx: &mut ArmEmitterContext) {
    let curr = ctx.curr_op.expect("no current opcode");
    let simd_op = curr.as_a32_simd();
    let (opc, u_flag, fbits) = match simd_op {
        OpCode32Simd::SimdCvtFFixed(d) => (d.simd.opc, d.simd.u_flag, d.fbits),
        _ => panic!("expected SimdCvtFFixed opcode"),
    };

    let to_fixed = opc == 1;

    if to_fixed {
        // F32 to S32 or U32 (fixed)
        emit_vector_unary_op_f32(ctx, |ctx, op1| {
            let scale = 2.0_f32.powi(fbits as i32);
            let scale_op = ctx.ctx.const_f32(scale);
            let scaled = ctx.ctx.multiply(op1, scale_op);
            emit_saturate_float_to_int(ctx, scaled, u_flag)
        });
    } else {
        // S32 or U32 (fixed) to F32
        emit_vector_unary_op_i32(
            ctx,
            |ctx, op1| {
                let float_value = emit_fp_convert(ctx, op1, OperandType::FP32, !u_flag);
                let inv_scale = 1.0_f32 / 2.0_f32.powi(fbits as i32);
                let inv_scale_op = ctx.ctx.const_f32(inv_scale);
                ctx.ctx.multiply(float_value, inv_scale_op)
            },
            !u_flag,
        );
    }
}

/// VCVT (float double/single conversion).
pub fn emit_vcvt_fd(ctx: &mut ArmEmitterContext) {
    let curr = ctx.curr_op.expect("no current opcode");
    let simd_op = curr.as_a32_simd();
    let (vd, vm, size) = match simd_op {
        OpCode32Simd::SimdS(d) => (d.vd, d.vm, d.size),
        _ => panic!("expected SimdS opcode"),
    };

    if size == 3 {
        // Double to single.
        let adj_vd = flip_vd_bits(vd, false);
        let fp = extract_scalar(ctx, OperandType::FP64, vm);
        let res = ctx.ctx.convert_to_fp(OperandType::FP32, fp);
        insert_scalar(ctx, adj_vd, res);
    } else {
        // Single to double.
        let adj_vd = flip_vd_bits(vd, true);
        let fp = extract_scalar(ctx, OperandType::FP32, vm);
        let res = ctx.ctx.convert_to_fp(OperandType::FP64, fp);
        insert_scalar(ctx, adj_vd, res);
    }
}

/// VCVT (float-to-integer / integer-to-float, scalar).
pub fn emit_vcvt_fi(ctx: &mut ArmEmitterContext) {
    let curr = ctx.curr_op.expect("no current opcode");
    let simd_op = curr.as_a32_simd();
    let (vd, vm, opc, opc2, size, register_size) = match simd_op {
        OpCode32Simd::SimdCvtFI(d) => (
            d.simd_s.vd,
            d.simd_s.vm,
            d.simd_s.opc,
            d.simd_s.opc2,
            d.simd_s.size,
            d.simd_s.register_size,
        ),
        _ => panic!("expected SimdCvtFI opcode"),
    };

    let to_integer = (opc2 & 0b100) != 0;
    let float_size = if register_size == RegisterSize::Int64 {
        OperandType::FP64
    } else {
        OperandType::FP32
    };

    if to_integer {
        let unsigned = (opc2 & 1) == 0;
        let round_with_fpscr = opc != 1;

        if !round_with_fpscr {
            // Host intrinsic emitted directly; the C# runtime CPU-feature / FastFP gate is unnecessary on this port's target host.
            emit_sse41_convert_int32(ctx, fp_rounding_mode::TOWARDS_ZERO, !unsigned);
        } else {
            let mut to_convert = extract_scalar(ctx, float_size, vm);
            // NOTE: Fast-path specialization is deferred; functional path is used.
            to_convert = emit_round_by_rmode(ctx, to_convert, size);
            let as_integer = emit_saturate_float_to_int(ctx, to_convert, unsigned);
            insert_scalar(ctx, vd, as_integer);
        }
    } else {
        let unsigned = opc == 0;
        let to_convert = extract_scalar(ctx, OperandType::I32, vm);
        let as_float = emit_fp_convert(ctx, to_convert, float_size, !unsigned);
        insert_scalar(ctx, vd, as_float);
    }
}

/// VCVTA/M/N/P (float-to-integer with specific rounding mode).
pub fn emit_vcvt_rm(ctx: &mut ArmEmitterContext) {
    let curr = ctx.curr_op.expect("no current opcode");
    let simd_op = curr.as_a32_simd();
    let (_vd, _vm, opc, opc2, _size, register_size) = match simd_op {
        OpCode32Simd::SimdCvtFI(d) => (
            d.simd_s.vd,
            d.simd_s.vm,
            d.simd_s.opc,
            d.simd_s.opc2,
            d.simd_s.size,
            d.simd_s.register_size,
        ),
        _ => panic!("expected SimdCvtFI opcode"),
    };

    let _float_size = if register_size == RegisterSize::Int64 {
        OperandType::FP64
    } else {
        OperandType::FP32
    };

    let unsigned = opc == 0;
    let rm = opc2 & 3;

    // Host intrinsic emitted directly; the C# runtime CPU-feature / FastFP gate is unnecessary on this port's target host.
    let round_mode = rm_to_round_mode(rm);
    emit_sse41_convert_int32(ctx, round_mode, !unsigned);
}

/// VCVT half-precision top/bottom.
pub fn emit_vcvt_tb(ctx: &mut ArmEmitterContext) {
    let curr = ctx.curr_op.expect("no current opcode");
    let simd_op = curr.as_a32_simd();
    let (vd, vm, op, t, size, _register_size) = match simd_op {
        OpCode32Simd::SimdCvtTB(d) => (d.vd, d.vm, d.op, d.t, d.size, d.register_size),
        _ => panic!("expected SimdCvtTB opcode"),
    };

    // Host intrinsic emitted directly; the C# runtime CPU-feature / FastFP gate is unnecessary on this port's target host.
    if op {
        // Convert to half.
        let src_ty = if size == 1 {
            OperandType::FP64
        } else {
            OperandType::FP32
        };
        let scalar = extract_scalar(ctx, src_ty, vm);
        let mut res = ctx.ctx.vector_create_scalar(scalar);
        if size == 1 {
            let zero = ctx.ctx.vector_zero();
            res = ctx.ctx.add_intrinsic(Intrinsic::X86_CVTSD2SS, &[zero, res]);
        }

        let round_ctrl = ctx
            .ctx
            .const_i32(x86_get_round_control(fp_rounding_mode::TO_NEAREST));
        res = ctx
            .ctx
            .add_intrinsic(Intrinsic::X86_VCVTPS2PH, &[res, round_ctrl]);
        let half = ctx.ctx.vector_extract16(res, 0);
        insert_scalar16(ctx, vd, t, half);
    } else {
        // Convert from half.
        let src16 = extract_scalar16(ctx, vm, t);
        let scalar = ctx.ctx.vector_create_scalar(src16);
        let mut res = ctx.ctx.add_intrinsic(Intrinsic::X86_VCVTPH2PS, &[scalar]);
        if size == 1 {
            let zero = ctx.ctx.vector_zero();
            res = ctx.ctx.add_intrinsic(Intrinsic::X86_CVTSS2SD, &[zero, res]);
        }

        let out_ty = if size == 1 {
            OperandType::I64
        } else {
            OperandType::I32
        };
        let val = ctx.ctx.vector_extract(out_ty, res, 0);
        insert_scalar(ctx, vd, val);
    }
}

/// VRINTA/M/N/P (floating-point scalar rounding).
pub fn emit_vrint_rm(ctx: &mut ArmEmitterContext) {
    let (_, _, size) = read_a32_simd_s(ctx);

    let curr = ctx.curr_op.expect("no current opcode");
    let opc2 = match curr.as_a32_simd() {
        OpCode32Simd::SimdS(d) => d.opc2,
        _ => panic!("expected SimdS opcode"),
    };
    let rm = opc2 & 3;

    // Host intrinsic emitted directly; the C# runtime CPU-feature / FastFP gate is unnecessary on this port's target host.
    emit_scalar_unary_op_simd32(ctx, |ctx, m| {
        let round_mode = rm_to_round_mode(rm);

        if round_mode != fp_rounding_mode::TO_NEAREST_AWAY {
            let inst = if (size & 1) == 0 {
                Intrinsic::X86_ROUNDSS
            } else {
                Intrinsic::X86_ROUNDSD
            };
            let ctrl = ctx.ctx.const_i32(x86_get_round_control(round_mode));
            ctx.ctx.add_intrinsic(inst, &[m, ctrl])
        } else {
            emit_sse41_round_to_nearest_with_ties_to_away_op_f(ctx, m, true)
        }
    });
}

/// VRINTA (vector rounding to nearest with ties to away).
pub fn emit_vrinta_v(ctx: &mut ArmEmitterContext) {
    // Host intrinsic emitted directly; the C# runtime CPU-feature / FastFP gate is unnecessary on this port's target host.
    emit_vector_unary_op_f32(ctx, |ctx, m| {
        emit_round_math_call(ctx, midpoint_rounding::AWAY_FROM_ZERO, m, 0)
    });
}

/// VRINTM (vector rounding towards minus infinity).
pub fn emit_vrintm_v(ctx: &mut ArmEmitterContext) {
    // Host intrinsic emitted directly; the C# runtime CPU-feature / FastFP gate is unnecessary on this port's target host.
    emit_vector_unary_op_simd32(ctx, |ctx, m| {
        let ctrl = ctx.ctx.const_i32(x86_get_round_control(
            fp_rounding_mode::TOWARDS_MINUS_INFINITY,
        ));
        ctx.ctx.add_intrinsic(Intrinsic::X86_ROUNDPS, &[m, ctrl])
    });
}

/// VRINTN (vector rounding to nearest with ties to even).
pub fn emit_vrintn_v(ctx: &mut ArmEmitterContext) {
    // Host intrinsic emitted directly; the C# runtime CPU-feature / FastFP gate is unnecessary on this port's target host.
    emit_vector_unary_op_simd32(ctx, |ctx, m| {
        let ctrl = ctx
            .ctx
            .const_i32(x86_get_round_control(fp_rounding_mode::TO_NEAREST));
        ctx.ctx.add_intrinsic(Intrinsic::X86_ROUNDPS, &[m, ctrl])
    });
}

/// VRINTP (vector rounding towards plus infinity).
pub fn emit_vrintp_v(ctx: &mut ArmEmitterContext) {
    // Host intrinsic emitted directly; the C# runtime CPU-feature / FastFP gate is unnecessary on this port's target host.
    emit_vector_unary_op_simd32(ctx, |ctx, m| {
        let ctrl = ctx.ctx.const_i32(x86_get_round_control(
            fp_rounding_mode::TOWARDS_PLUS_INFINITY,
        ));
        ctx.ctx.add_intrinsic(Intrinsic::X86_ROUNDPS, &[m, ctrl])
    });
}

/// VRINTR (scalar rounding by current FPSCR mode).
pub fn emit_vrintr_s(ctx: &mut ArmEmitterContext) {
    let (_, _, size) = read_a32_simd_s(ctx);
    // Host intrinsic emitted directly; the C# runtime CPU-feature / FastFP gate is unnecessary on this port's target host.
    emit_scalar_unary_op_f32(ctx, |ctx, op1| emit_round_by_rmode(ctx, op1, size));
}

/// VRINTZ (scalar rounding towards zero).
pub fn emit_vrint_z(ctx: &mut ArmEmitterContext) {
    let (_, _, size) = read_a32_simd_s(ctx);

    // Host intrinsic emitted directly; the C# runtime CPU-feature / FastFP gate is unnecessary on this port's target host.
    emit_scalar_unary_op_simd32(ctx, |ctx, m| {
        let inst = if (size & 1) == 0 {
            Intrinsic::X86_ROUNDSS
        } else {
            Intrinsic::X86_ROUNDSD
        };
        let ctrl = ctx
            .ctx
            .const_i32(x86_get_round_control(fp_rounding_mode::TOWARDS_ZERO));
        ctx.ctx.add_intrinsic(inst, &[m, ctrl])
    });
}

/// VRINTX (scalar rounding using FPCR mode, signals inexact).
pub fn emit_vrintx_s(ctx: &mut ArmEmitterContext) {
    let (_, _, size) = read_a32_simd_s(ctx);
    // Host intrinsic emitted directly; the C# runtime CPU-feature / FastFP gate is unnecessary on this port's target host.
    emit_scalar_unary_op_f32(ctx, |ctx, op1| emit_round_by_rmode(ctx, op1, size));
}

// =========================================================================
// Private SSE conversion helpers
// =========================================================================

/// Map rm (0-3) to `FpRoundingMode` constant.
fn rm_to_round_mode(rm: u32) -> u32 {
    match rm {
        0b00 => fp_rounding_mode::TO_NEAREST_AWAY,
        0b01 => fp_rounding_mode::TO_NEAREST,
        0b10 => fp_rounding_mode::TOWARDS_PLUS_INFINITY,
        0b11 => fp_rounding_mode::TOWARDS_MINUS_INFINITY,
        _ => panic!("invalid rm value {rm}"),
    }
}

/// SSE4.1 scalar float-to-int conversion.
fn emit_sse41_convert_int32(ctx: &mut ArmEmitterContext, round_mode: u32, signed: bool) {
    let curr = ctx.curr_op.expect("no current opcode");
    let simd_op = curr.as_a32_simd();
    let (vd, vm, size) = match simd_op {
        OpCode32Simd::SimdCvtFI(d) => (d.simd_s.vd, d.simd_s.vm, d.simd_s.size),
        _ => panic!("expected SimdCvtFI opcode"),
    };

    let double_size = (size & 1) != 0;
    let shift = if double_size { 1 } else { 2 };
    let n = get_vec_a32(ctx, (vm >> shift) as i32);
    let n = emit_swap_scalar(ctx, n, vm, double_size);

    if !double_size {
        // Single precision path.
        let ordered_q = ctx.ctx.const_i32(CmpCondition::OrderedQ as i32);
        let n_res = ctx
            .ctx
            .add_intrinsic(Intrinsic::X86_CMPSS, &[n, n, ordered_q]);
        let mut n_res = ctx.ctx.add_intrinsic(Intrinsic::X86_PAND, &[n_res, n]);

        if round_mode != fp_rounding_mode::TO_NEAREST_AWAY {
            let ctrl = ctx.ctx.const_i32(x86_get_round_control(round_mode));
            n_res = ctx
                .ctx
                .add_intrinsic(Intrinsic::X86_ROUNDSS, &[n_res, ctrl]);
        } else {
            n_res = emit_sse41_round_to_nearest_with_ties_to_away_op_f(ctx, n_res, true);
        }

        let zero = ctx.ctx.vector_zero();

        let mut n_int_or_long2 = OperandId::NONE;

        if !signed {
            let nle = ctx.ctx.const_i32(CmpCondition::NotLessThanOrEqual as i32);
            let n_cmp = ctx
                .ctx
                .add_intrinsic(Intrinsic::X86_CMPSS, &[n_res, zero, nle]);
            n_res = ctx.ctx.add_intrinsic(Intrinsic::X86_PAND, &[n_res, n_cmp]);
        }

        // 0x4F000000 = 2.14748365E9f (2147483648)
        let fp_max_val_mask = x86_get_scalar_i32(ctx, 0x4F00_0000);

        let n_int_or_long = ctx.ctx.add_intrinsic_int(Intrinsic::X86_CVTSS2SI, &[n_res]);

        if !signed {
            n_res = ctx
                .ctx
                .add_intrinsic(Intrinsic::X86_SUBSS, &[n_res, fp_max_val_mask]);

            let nle = ctx.ctx.const_i32(CmpCondition::NotLessThanOrEqual as i32);
            let n_cmp = ctx
                .ctx
                .add_intrinsic(Intrinsic::X86_CMPSS, &[n_res, zero, nle]);
            n_res = ctx.ctx.add_intrinsic(Intrinsic::X86_PAND, &[n_res, n_cmp]);

            n_int_or_long2 = ctx.ctx.add_intrinsic_int(Intrinsic::X86_CVTSS2SI, &[n_res]);
        }

        let nlt = ctx.ctx.const_i32(CmpCondition::NotLessThan as i32);
        let n_res = ctx
            .ctx
            .add_intrinsic(Intrinsic::X86_CMPSS, &[n_res, fp_max_val_mask, nlt]);
        let n_int = ctx.ctx.add_intrinsic_int(Intrinsic::X86_CVTSI2SI, &[n_res]);

        let d_res = if signed {
            ctx.ctx.bitwise_exclusive_or(n_int_or_long, n_int)
        } else {
            let xor = ctx.ctx.bitwise_exclusive_or(n_int_or_long2, n_int);
            ctx.ctx.add(xor, n_int_or_long)
        };

        insert_scalar(ctx, vd, d_res);
    } else {
        // Double precision path.
        let ordered_q = ctx.ctx.const_i32(CmpCondition::OrderedQ as i32);
        let n_res = ctx
            .ctx
            .add_intrinsic(Intrinsic::X86_CMPSD, &[n, n, ordered_q]);
        let mut n_res = ctx.ctx.add_intrinsic(Intrinsic::X86_PAND, &[n_res, n]);

        if round_mode != fp_rounding_mode::TO_NEAREST_AWAY {
            let ctrl = ctx.ctx.const_i32(x86_get_round_control(round_mode));
            n_res = ctx
                .ctx
                .add_intrinsic(Intrinsic::X86_ROUNDSD, &[n_res, ctrl]);
        } else {
            n_res = emit_sse41_round_to_nearest_with_ties_to_away_op_f(ctx, n_res, true);
        }

        let zero = ctx.ctx.vector_zero();

        let mut n_int_or_long2 = OperandId::NONE;

        if !signed {
            let nle = ctx.ctx.const_i32(CmpCondition::NotLessThanOrEqual as i32);
            let n_cmp = ctx
                .ctx
                .add_intrinsic(Intrinsic::X86_CMPSD, &[n_res, zero, nle]);
            n_res = ctx.ctx.add_intrinsic(Intrinsic::X86_PAND, &[n_res, n_cmp]);
        }

        // 0x41E0000000000000 = 2147483648.0 (f64)
        let fp_max_val_mask = x86_get_scalar_i64(ctx, 0x41E0_0000_0000_0000);

        let n_int_or_long = ctx.ctx.add_intrinsic_int(Intrinsic::X86_CVTSD2SI, &[n_res]);

        if !signed {
            n_res = ctx
                .ctx
                .add_intrinsic(Intrinsic::X86_SUBSD, &[n_res, fp_max_val_mask]);

            let nle = ctx.ctx.const_i32(CmpCondition::NotLessThanOrEqual as i32);
            let n_cmp = ctx
                .ctx
                .add_intrinsic(Intrinsic::X86_CMPSD, &[n_res, zero, nle]);
            n_res = ctx.ctx.add_intrinsic(Intrinsic::X86_PAND, &[n_res, n_cmp]);

            n_int_or_long2 = ctx.ctx.add_intrinsic_int(Intrinsic::X86_CVTSD2SI, &[n_res]);
        }

        let nlt = ctx.ctx.const_i32(CmpCondition::NotLessThan as i32);
        let n_res = ctx
            .ctx
            .add_intrinsic(Intrinsic::X86_CMPSD, &[n_res, fp_max_val_mask, nlt]);
        let n_long = ctx
            .ctx
            .add_intrinsic_long(Intrinsic::X86_CVTSI2SI, &[n_res]);
        let n_long = ctx.ctx.convert_i64_to_i32(n_long);

        let d_res = if signed {
            ctx.ctx.bitwise_exclusive_or(n_int_or_long, n_long)
        } else {
            let xor = ctx.ctx.bitwise_exclusive_or(n_int_or_long2, n_long);
            ctx.ctx.add(xor, n_int_or_long)
        };

        insert_scalar(ctx, vd, d_res);
    }
}

/// SSE4.1 vector float-to-int conversion.
fn emit_sse41_convert_vector32(ctx: &mut ArmEmitterContext, round_mode: u32, signed: bool) {
    let op = read_a32_simd(ctx);
    let size_f = op.size & 1;

    emit_vector_unary_op_simd32(ctx, |ctx, n| {
        if size_f == 0 {
            // Single precision (F32).
            let ordered_q = ctx.ctx.const_i32(CmpCondition::OrderedQ as i32);
            let n_res = ctx
                .ctx
                .add_intrinsic(Intrinsic::X86_CMPPS, &[n, n, ordered_q]);
            let n_res = ctx.ctx.add_intrinsic(Intrinsic::X86_PAND, &[n_res, n]);

            let ctrl = ctx.ctx.const_i32(x86_get_round_control(round_mode));
            let mut n_res = ctx
                .ctx
                .add_intrinsic(Intrinsic::X86_ROUNDPS, &[n_res, ctrl]);

            let zero = ctx.ctx.vector_zero();
            if !signed {
                let nle = ctx.ctx.const_i32(CmpCondition::NotLessThanOrEqual as i32);
                let n_cmp = ctx
                    .ctx
                    .add_intrinsic(Intrinsic::X86_CMPPS, &[n_res, zero, nle]);
                n_res = ctx.ctx.add_intrinsic(Intrinsic::X86_PAND, &[n_res, n_cmp]);
            }

            // 0x4F000000 = 2.14748365E9f (2147483648)
            let fp_max_val_mask = x86_get_all_elements_i32(ctx, 0x4F00_0000);

            let n_int = ctx.ctx.add_intrinsic(Intrinsic::X86_CVTPS2DQ, &[n_res]);
            let mut n_int2 = OperandId::NONE;

            if !signed {
                n_res = ctx
                    .ctx
                    .add_intrinsic(Intrinsic::X86_SUBPS, &[n_res, fp_max_val_mask]);

                let nle = ctx.ctx.const_i32(CmpCondition::NotLessThanOrEqual as i32);
                let n_cmp = ctx
                    .ctx
                    .add_intrinsic(Intrinsic::X86_CMPPS, &[n_res, zero, nle]);
                n_res = ctx.ctx.add_intrinsic(Intrinsic::X86_PAND, &[n_res, n_cmp]);

                n_int2 = ctx.ctx.add_intrinsic(Intrinsic::X86_CVTPS2DQ, &[n_res]);
            }

            let nlt = ctx.ctx.const_i32(CmpCondition::NotLessThan as i32);
            let n_res = ctx
                .ctx
                .add_intrinsic(Intrinsic::X86_CMPPS, &[n_res, fp_max_val_mask, nlt]);

            if signed {
                ctx.ctx.add_intrinsic(Intrinsic::X86_PXOR, &[n_int, n_res])
            } else {
                let d_res = ctx.ctx.add_intrinsic(Intrinsic::X86_PXOR, &[n_int2, n_res]);
                ctx.ctx.add_intrinsic(Intrinsic::X86_PADDD, &[d_res, n_int])
            }
        } else {
            // Double precision (F64).
            let ordered_q = ctx.ctx.const_i32(CmpCondition::OrderedQ as i32);
            let n_res = ctx
                .ctx
                .add_intrinsic(Intrinsic::X86_CMPPD, &[n, n, ordered_q]);
            let n_res = ctx.ctx.add_intrinsic(Intrinsic::X86_PAND, &[n_res, n]);

            let ctrl = ctx.ctx.const_i32(x86_get_round_control(round_mode));
            let mut n_res = ctx
                .ctx
                .add_intrinsic(Intrinsic::X86_ROUNDPD, &[n_res, ctrl]);

            let zero = ctx.ctx.vector_zero();
            if !signed {
                let nle = ctx.ctx.const_i32(CmpCondition::NotLessThanOrEqual as i32);
                let n_cmp = ctx
                    .ctx
                    .add_intrinsic(Intrinsic::X86_CMPPD, &[n_res, zero, nle]);
                n_res = ctx.ctx.add_intrinsic(Intrinsic::X86_PAND, &[n_res, n_cmp]);
            }

            // 0x43E0000000000000 = 9.2233720368547760E18 (9223372036854775808)
            let fp_max_val_mask = x86_get_all_elements_i64(ctx, 0x43E0_0000_0000_0000);

            let n_long = emit_sse2_cvt_double_to_int64_op_f(ctx, n_res, false);
            let mut n_long2 = OperandId::NONE;

            if !signed {
                n_res = ctx
                    .ctx
                    .add_intrinsic(Intrinsic::X86_SUBPD, &[n_res, fp_max_val_mask]);

                let nle = ctx.ctx.const_i32(CmpCondition::NotLessThanOrEqual as i32);
                let n_cmp = ctx
                    .ctx
                    .add_intrinsic(Intrinsic::X86_CMPPD, &[n_res, zero, nle]);
                n_res = ctx.ctx.add_intrinsic(Intrinsic::X86_PAND, &[n_res, n_cmp]);

                n_long2 = emit_sse2_cvt_double_to_int64_op_f(ctx, n_res, false);
            }

            let nlt = ctx.ctx.const_i32(CmpCondition::NotLessThan as i32);
            let n_res = ctx
                .ctx
                .add_intrinsic(Intrinsic::X86_CMPPD, &[n_res, fp_max_val_mask, nlt]);

            if signed {
                ctx.ctx.add_intrinsic(Intrinsic::X86_PXOR, &[n_long, n_res])
            } else {
                let d_res = ctx
                    .ctx
                    .add_intrinsic(Intrinsic::X86_PXOR, &[n_long2, n_res]);
                ctx.ctx
                    .add_intrinsic(Intrinsic::X86_PADDQ, &[d_res, n_long])
            }
        }
    });
}
