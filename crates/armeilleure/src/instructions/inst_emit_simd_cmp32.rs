// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! A32 SIMD comparison instruction emitters (ported from `InstEmitSimdCmp32.cs`).

#![allow(
    dead_code,
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    clippy::missing_const_for_fn,
    clippy::needless_pass_by_ref_mut,
    clippy::redundant_pub_crate,
    clippy::similar_names,
    clippy::too_many_arguments,
    clippy::too_many_lines
)]

use crate::intermediate_repr::{BasicBlockFrequency, Intrinsic, OperandId, OperandType};
use crate::state::FpState;
use crate::translation::{ArmEmitterContext, EmitterContext};

use super::inst_emit_helper::{get_vec_a32, set_fp_flag};
use super::inst_emit_simd_helper32::{
    emit_swap_scalar, emit_vector_binary_op_simd32, emit_vector_binary_op_sx32,
    emit_vector_binary_op_zx32, emit_vector_unary_op_simd32, emit_vector_unary_op_sx32,
    emit_vector_unary_op_zx32, read_a32_simd,
};
use super::inst_emit_simd_helper32_arm64::CmpCondition;

// =========================================================================
// Type alias for integer compare dispatch
// =========================================================================

type CmpFn = fn(&mut EmitterContext, OperandId, OperandId) -> OperandId;

// =========================================================================
// VCEQ
// =========================================================================

pub fn emit_vceq_v(ctx: &mut ArmEmitterContext) {
    // Host intrinsic emitted directly; the C# runtime CPU-feature / FastFP gate is unnecessary on this port's target host.
    emit_sse2_or_avx_cmp_op_f32(ctx, CmpCondition::Equal, false);
}

pub fn emit_vceq_i(ctx: &mut ArmEmitterContext) {
    emit_cmp_op_i32(
        ctx,
        EmitterContext::i_compare_equal,
        EmitterContext::i_compare_equal,
        false,
        false,
    );
}

pub fn emit_vceq_z(ctx: &mut ArmEmitterContext) {
    let op = read_a32_simd(ctx);

    if op.f {
        // Host intrinsic emitted directly; the C# runtime CPU-feature / FastFP gate is unnecessary on this port's target host.
        emit_sse2_or_avx_cmp_op_f32(ctx, CmpCondition::Equal, true);
    } else {
        emit_cmp_op_i32(
            ctx,
            EmitterContext::i_compare_equal,
            EmitterContext::i_compare_equal,
            true,
            false,
        );
    }
}

// =========================================================================
// VCGE
// =========================================================================

pub fn emit_vcge_v(ctx: &mut ArmEmitterContext) {
    // Host intrinsic emitted directly; the C# runtime CPU-feature / FastFP gate is unnecessary on this port's target host.
    emit_sse2_or_avx_cmp_op_f32(ctx, CmpCondition::GreaterThanOrEqual, false);
}

pub fn emit_vcge_i(ctx: &mut ArmEmitterContext) {
    let op = read_a32_simd(ctx);
    emit_cmp_op_i32(
        ctx,
        EmitterContext::i_compare_greater_or_equal,
        EmitterContext::i_compare_greater_or_equal_ui,
        false,
        !op.u_flag,
    );
}

pub fn emit_vcge_z(ctx: &mut ArmEmitterContext) {
    let op = read_a32_simd(ctx);

    if op.f {
        // Host intrinsic emitted directly; the C# runtime CPU-feature / FastFP gate is unnecessary on this port's target host.
        emit_sse2_or_avx_cmp_op_f32(ctx, CmpCondition::GreaterThanOrEqual, true);
    } else {
        emit_cmp_op_i32(
            ctx,
            EmitterContext::i_compare_greater_or_equal,
            EmitterContext::i_compare_greater_or_equal_ui,
            true,
            true,
        );
    }
}

// =========================================================================
// VCGT
// =========================================================================

pub fn emit_vcgt_v(ctx: &mut ArmEmitterContext) {
    // Host intrinsic emitted directly; the C# runtime CPU-feature / FastFP gate is unnecessary on this port's target host.
    emit_sse2_or_avx_cmp_op_f32(ctx, CmpCondition::GreaterThan, false);
}

pub fn emit_vcgt_i(ctx: &mut ArmEmitterContext) {
    let op = read_a32_simd(ctx);
    emit_cmp_op_i32(
        ctx,
        EmitterContext::i_compare_greater,
        EmitterContext::i_compare_greater_ui,
        false,
        !op.u_flag,
    );
}

pub fn emit_vcgt_z(ctx: &mut ArmEmitterContext) {
    let op = read_a32_simd(ctx);

    if op.f {
        // Host intrinsic emitted directly; the C# runtime CPU-feature / FastFP gate is unnecessary on this port's target host.
        emit_sse2_or_avx_cmp_op_f32(ctx, CmpCondition::GreaterThan, true);
    } else {
        emit_cmp_op_i32(
            ctx,
            EmitterContext::i_compare_greater,
            EmitterContext::i_compare_greater_ui,
            true,
            true,
        );
    }
}

// =========================================================================
// VCLE / VCLT (zero only)
// =========================================================================

pub fn emit_vcle_z(ctx: &mut ArmEmitterContext) {
    let op = read_a32_simd(ctx);

    if op.f {
        // Host intrinsic emitted directly; the C# runtime CPU-feature / FastFP gate is unnecessary on this port's target host.
        emit_sse2_or_avx_cmp_op_f32(ctx, CmpCondition::LessThanOrEqual, true);
    } else {
        emit_cmp_op_i32(
            ctx,
            EmitterContext::i_compare_less_or_equal,
            EmitterContext::i_compare_less_or_equal_ui,
            true,
            true,
        );
    }
}

pub fn emit_vclt_z(ctx: &mut ArmEmitterContext) {
    let op = read_a32_simd(ctx);

    if op.f {
        // Host intrinsic emitted directly; the C# runtime CPU-feature / FastFP gate is unnecessary on this port's target host.
        emit_sse2_or_avx_cmp_op_f32(ctx, CmpCondition::LessThan, true);
    } else {
        emit_cmp_op_i32(
            ctx,
            EmitterContext::i_compare_less,
            EmitterContext::i_compare_less_ui,
            true,
            true,
        );
    }
}

// =========================================================================
// VCMP / VCMPE
// =========================================================================

pub fn emit_vcmp(ctx: &mut ArmEmitterContext) {
    // Host intrinsic emitted directly; the C# runtime CPU-feature / FastFP gate is unnecessary on this port's target host.
    emit_vcmp_or_vcmpe(ctx, false);
}

pub fn emit_vcmpe(ctx: &mut ArmEmitterContext) {
    // Host intrinsic emitted directly; the C# runtime CPU-feature / FastFP gate is unnecessary on this port's target host.
    emit_vcmp_or_vcmpe(ctx, false);
}

// =========================================================================
// Private helpers
// =========================================================================

fn zeros_or_ones(
    ctx: &mut EmitterContext,
    from_bool: OperandId,
    base_type: OperandType,
) -> OperandId {
    let ones = if base_type == OperandType::I64 {
        ctx.const_i64(-1)
    } else {
        ctx.const_i32(-1)
    };
    let zero = ctx.const_typed(base_type, 0);
    ctx.conditional_select(from_bool, ones, zero)
}

fn emit_cmp_op_i32(
    ctx: &mut ArmEmitterContext,
    signed_op: CmpFn,
    unsigned_op: CmpFn,
    zero: bool,
    signed: bool,
) {
    if zero {
        if signed {
            emit_vector_unary_op_sx32(ctx, |ctx, m| {
                let ty = ctx.ctx.operand(m).ty;
                let zero_v = if ty == OperandType::I64 {
                    ctx.ctx.const_i64(0)
                } else {
                    ctx.ctx.const_i32(0)
                };
                let cmp = signed_op(&mut ctx.ctx, m, zero_v);
                zeros_or_ones(&mut ctx.ctx, cmp, ty)
            });
        } else {
            emit_vector_unary_op_zx32(ctx, |ctx, m| {
                let ty = ctx.ctx.operand(m).ty;
                let zero_v = if ty == OperandType::I64 {
                    ctx.ctx.const_i64(0)
                } else {
                    ctx.ctx.const_i32(0)
                };
                let cmp = unsigned_op(&mut ctx.ctx, m, zero_v);
                zeros_or_ones(&mut ctx.ctx, cmp, ty)
            });
        }
    } else if signed {
        emit_vector_binary_op_sx32(ctx, |ctx, n, m| {
            let ty = ctx.ctx.operand(n).ty;
            let cmp = signed_op(&mut ctx.ctx, n, m);
            zeros_or_ones(&mut ctx.ctx, cmp, ty)
        });
    } else {
        emit_vector_binary_op_zx32(ctx, |ctx, n, m| {
            let ty = ctx.ctx.operand(n).ty;
            let cmp = unsigned_op(&mut ctx.ctx, n, m);
            zeros_or_ones(&mut ctx.ctx, cmp, ty)
        });
    }
}

fn emit_vcmp_or_vcmpe(ctx: &mut ArmEmitterContext, signal_nans: bool) {
    let (vd, vm, size) = super::inst_emit_simd_helper32::read_a32_simd_s(ctx);

    let cmp_with_zero = {
        let curr = ctx.curr_op.expect("no current opcode");
        let op = curr.as_a32_simd();
        match op {
            crate::decoders::OpCode32Simd::SimdS(d) => (d.opc & 2) != 0,
            _ => false,
        }
    };

    let size_f = size & 1;

    // Host intrinsic emitted directly; the C# runtime CPU-feature / FastFP gate is unnecessary on this port's target host.
    {
        let cmp_ordered = if signal_nans {
            CmpCondition::OrderedS
        } else {
            CmpCondition::OrderedQ
        };

        let double_size = size_f != 0;
        let shift = if double_size { 1 } else { 2 };
        let mut m = get_vec_a32(ctx, (vm >> shift) as i32);
        let mut n = get_vec_a32(ctx, (vd >> shift) as i32);

        n = emit_swap_scalar(ctx, n, vd, double_size);
        m = if cmp_with_zero {
            ctx.ctx.vector_zero()
        } else {
            emit_swap_scalar(ctx, m, vm, double_size)
        };

        let lbl_nan = ctx.ctx.label();
        let lbl_end = ctx.ctx.label();

        let (cmp_inst, ge_inst, eq_inst, lt_inst) = if double_size {
            (
                Intrinsic::X86_CMPSD,
                Intrinsic::X86_COMISDGE,
                Intrinsic::X86_COMISDEQ,
                Intrinsic::X86_COMISDLT,
            )
        } else {
            (
                Intrinsic::X86_CMPSS,
                Intrinsic::X86_COMISSGE,
                Intrinsic::X86_COMISSEQ,
                Intrinsic::X86_COMISSLT,
            )
        };

        let cmp_cond = ctx.ctx.const_i32(cmp_ordered as i32);
        let ord_mask = ctx.ctx.add_intrinsic(cmp_inst, &[n, m, cmp_cond]);

        let is_ordered = if double_size {
            ctx.ctx
                .add_intrinsic_long(Intrinsic::X86_CVTSI2SI, &[ord_mask])
        } else {
            ctx.ctx
                .add_intrinsic_int(Intrinsic::X86_CVTSI2SI, &[ord_mask])
        };

        ctx.ctx
            .branch_if_false(lbl_nan, is_ordered, BasicBlockFrequency::Default);

        let cf = ctx.ctx.add_intrinsic_int(ge_inst, &[n, m]);
        let zf = ctx.ctx.add_intrinsic_int(eq_inst, &[n, m]);
        let nf = ctx.ctx.add_intrinsic_int(lt_inst, &[n, m]);

        let zero = ctx.ctx.const_i32(0);
        set_fp_flag(ctx, FpState::VFlag, zero);
        set_fp_flag(ctx, FpState::CFlag, cf);
        set_fp_flag(ctx, FpState::ZFlag, zf);
        set_fp_flag(ctx, FpState::NFlag, nf);

        ctx.ctx.branch(lbl_end);

        ctx.ctx.mark_label(lbl_nan, BasicBlockFrequency::Default);

        let one = ctx.ctx.const_i32(1);
        let zero = ctx.ctx.const_i32(0);
        set_fp_flag(ctx, FpState::VFlag, one);
        set_fp_flag(ctx, FpState::CFlag, one);
        set_fp_flag(ctx, FpState::ZFlag, zero);
        set_fp_flag(ctx, FpState::NFlag, zero);

        ctx.ctx.mark_label(lbl_end, BasicBlockFrequency::Default);
    }
}

fn emit_set_fpscr_nzcv(ctx: &mut ArmEmitterContext, nzcv: OperandId) {
    fn extract(ctx: &mut EmitterContext, value: OperandId, bit: u32) -> OperandId {
        let v = if bit != 0 {
            let shift = ctx.const_i32(bit as i32);
            ctx.shift_right_ui(value, shift)
        } else {
            value
        };
        let one = ctx.const_i32(1);
        ctx.bitwise_and(v, one)
    }

    let v = extract(&mut ctx.ctx, nzcv, 0);
    set_fp_flag(ctx, FpState::VFlag, v);
    let c = extract(&mut ctx.ctx, nzcv, 1);
    set_fp_flag(ctx, FpState::CFlag, c);
    let z = extract(&mut ctx.ctx, nzcv, 2);
    set_fp_flag(ctx, FpState::ZFlag, z);
    let n = extract(&mut ctx.ctx, nzcv, 3);
    set_fp_flag(ctx, FpState::NFlag, n);
}

fn emit_sse2_or_avx_cmp_op_f32(ctx: &mut ArmEmitterContext, cond: CmpCondition, zero: bool) {
    let op = read_a32_simd(ctx);

    let size_f = op.size & 1;
    let inst = if size_f == 0 {
        Intrinsic::X86_CMPPS
    } else {
        Intrinsic::X86_CMPPD
    };

    let cond_imm = ctx.ctx.const_i32(cond as i32);

    if zero {
        emit_vector_unary_op_simd32(ctx, |ctx, m| {
            let zero_vec = ctx.ctx.vector_zero();
            ctx.ctx.add_intrinsic(inst, &[m, zero_vec, cond_imm])
        });
    } else {
        emit_vector_binary_op_simd32(
            ctx,
            |ctx, n, m| ctx.ctx.add_intrinsic(inst, &[n, m, cond_imm]),
            -1,
        );
    }
}
