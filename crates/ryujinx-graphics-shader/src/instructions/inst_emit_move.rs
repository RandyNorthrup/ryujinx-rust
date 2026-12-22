// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! Move, select, and special-register instruction emitters.

#![allow(
    dead_code,
    unsafe_code,
    missing_docs,
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::too_many_arguments
)]

use crate::decoders::inst_decoders::{
    InstMov32i, InstMovC, InstMovI, InstMovR, InstR2pC, InstR2pI, InstR2pR, InstS2r, InstSelC,
    InstSelI, InstSelR,
};
use crate::decoders::operand_enums::{ByteSel, SReg};
use crate::enums::ShaderStage;
use crate::ir::{IoVariable, Operand, RegisterType, StorageKind};
use crate::translation::emitter_context::{self, EmitterContext};
use crate::translation::register_consts;

use super::inst_emit_helper::{
    get_dest, get_predicate, get_src_cbuf, get_src_imm, get_src_reg, imm20_to_sint,
};

// -----------------------------------------------------------------------
// MOV variants
// -----------------------------------------------------------------------

/// MOV (register source).
pub fn mov_r(context: &mut EmitterContext) {
    let op = unsafe { context.get_op::<InstMovR>() };
    let src = get_src_reg(context, op.src_a() as i32, false);
    context.copy_to(get_dest(op.dest() as i32), src);
}

/// MOV (immediate source).
pub fn mov_i(context: &mut EmitterContext) {
    let op = unsafe { context.get_op::<InstMovI>() };
    let src = get_src_imm(context, op.imm20() as i32, false);
    context.copy_to(get_dest(op.dest() as i32), src);
}

/// MOV (constant-buffer source).
pub fn mov_c(context: &mut EmitterContext) {
    let op = unsafe { context.get_op::<InstMovC>() };
    let src = get_src_cbuf(
        context,
        op.cbuf_slot() as i32,
        op.cbuf_offset() as i32,
        false,
    );
    context.copy_to(get_dest(op.dest() as i32), src);
}

/// MOV (32-bit immediate source).
pub fn mov_32i(context: &mut EmitterContext) {
    let op = unsafe { context.get_op::<InstMov32i>() };
    let src = get_src_imm(context, op.imm32() as i32, false);
    context.copy_to(get_dest(op.dest() as i32), src);
}

// -----------------------------------------------------------------------
// R2P -- register to predicate/CC
// -----------------------------------------------------------------------

/// R2P (register source for mask).
pub fn r2p_r(context: &mut EmitterContext) {
    let op = unsafe { context.get_op::<InstR2pR>() };
    let value = get_src_reg(context, op.src_a() as i32, false);
    let mask = get_src_reg(context, op.src_b() as i32, false);
    emit_r2p(context, value, mask, op.byte_sel(), op.ccpr());
}

/// R2P (immediate source for mask).
pub fn r2p_i(context: &mut EmitterContext) {
    let op = unsafe { context.get_op::<InstR2pI>() };
    let value = get_src_reg(context, op.src_a() as i32, false);
    let mask = get_src_imm(context, imm20_to_sint(op.imm20() as i32), false);
    emit_r2p(context, value, mask, op.byte_sel(), op.ccpr());
}

/// R2P (constant-buffer source for mask).
pub fn r2p_c(context: &mut EmitterContext) {
    let op = unsafe { context.get_op::<InstR2pC>() };
    let value = get_src_reg(context, op.src_a() as i32, false);
    let mask = get_src_cbuf(
        context,
        op.cbuf_slot() as i32,
        op.cbuf_offset() as i32,
        false,
    );
    emit_r2p(context, value, mask, op.byte_sel(), op.ccpr());
}

// -----------------------------------------------------------------------
// S2R -- special register to register
// -----------------------------------------------------------------------

/// S2R -- move special register to GPR.
pub fn s2r(context: &mut EmitterContext) {
    let op = unsafe { context.get_op::<InstS2r>() };
    let src = emit_sreg(context, op.s_reg());
    context.copy_to(get_dest(op.dest() as i32), src);
}

/// Emits an IR load for a hardware special register (`SReg`).
pub(crate) fn emit_sreg(context: &mut EmitterContext, sreg: SReg) -> Operand {
    match sreg {
        SReg::LaneId => emit_load_subgroup_lane_id(context),

        SReg::InvocationId => {
            if context.definitions.stage == ShaderStage::Compute {
                context.load_binding_1(
                    StorageKind::Input,
                    IoVariable::ThreadId as i32,
                    emitter_context::const_val(0),
                )
            } else {
                context.load_binding(StorageKind::Input, IoVariable::InvocationId as i32)
            }
        }

        SReg::YDirection => emitter_context::const_f(1.0), // NOTE: [upstream] GPU register

        SReg::ThreadKill => {
            if context.definitions.stage == ShaderStage::Fragment {
                context.load_binding(StorageKind::Input, IoVariable::ThreadKill as i32)
            } else {
                emitter_context::const_val(0)
            }
        }

        SReg::InvocationInfo => {
            let stage = context.definitions.stage;
            if stage != ShaderStage::Compute && stage != ShaderStage::Fragment {
                if stage == ShaderStage::TessellationControl
                    || stage == ShaderStage::TessellationEvaluation
                {
                    let pv =
                        context.load_binding(StorageKind::Input, IoVariable::PatchVertices as i32);
                    context.shift_left(pv, emitter_context::const_val(16))
                } else {
                    let count = context.definitions.input_topology().input_vertex_count();
                    emitter_context::const_val((count << 16) as i32)
                }
            } else {
                emitter_context::const_val(0)
            }
        }

        SReg::TId => {
            let tid_x = context.load_binding_1(
                StorageKind::Input,
                IoVariable::ThreadId as i32,
                emitter_context::const_val(0),
            );
            let tid_y = context.load_binding_1(
                StorageKind::Input,
                IoVariable::ThreadId as i32,
                emitter_context::const_val(1),
            );
            let tid_z = context.load_binding_1(
                StorageKind::Input,
                IoVariable::ThreadId as i32,
                emitter_context::const_val(2),
            );
            let tid_y = context.shift_left(tid_y, emitter_context::const_val(16));
            let tid_z = context.shift_left(tid_z, emitter_context::const_val(26));
            let yz = context.bitwise_or(tid_y, tid_z);
            context.bitwise_or(tid_x, yz)
        }

        SReg::TIdX => context.load_binding_1(
            StorageKind::Input,
            IoVariable::ThreadId as i32,
            emitter_context::const_val(0),
        ),
        SReg::TIdY => context.load_binding_1(
            StorageKind::Input,
            IoVariable::ThreadId as i32,
            emitter_context::const_val(1),
        ),
        SReg::TIdZ => context.load_binding_1(
            StorageKind::Input,
            IoVariable::ThreadId as i32,
            emitter_context::const_val(2),
        ),

        SReg::CtaIdX => context.load_binding_1(
            StorageKind::Input,
            IoVariable::CtaId as i32,
            emitter_context::const_val(0),
        ),
        SReg::CtaIdY => context.load_binding_1(
            StorageKind::Input,
            IoVariable::CtaId as i32,
            emitter_context::const_val(1),
        ),
        SReg::CtaIdZ => context.load_binding_1(
            StorageKind::Input,
            IoVariable::CtaId as i32,
            emitter_context::const_val(2),
        ),

        SReg::EqMask => emit_load_subgroup_mask(context, IoVariable::SubgroupEqMask),
        SReg::LtMask => emit_load_subgroup_mask(context, IoVariable::SubgroupLtMask),
        SReg::LeMask => emit_load_subgroup_mask(context, IoVariable::SubgroupLeMask),
        SReg::GtMask => emit_load_subgroup_mask(context, IoVariable::SubgroupGtMask),
        SReg::GeMask => emit_load_subgroup_mask(context, IoVariable::SubgroupGeMask),

        // Host shades at 1x1 pixels per fragment: X=1 (bits 8..15), Y=1 (bits 16..23).
        SReg::VariableRate => emitter_context::const_val(0x10100),

        _ => emitter_context::const_val(0),
    }
}

pub(crate) fn emit_load_subgroup_lane_id(context: &mut EmitterContext) -> Operand {
    let subgroup_size = context.gpu_accessor().query_host_subgroup_size();
    if subgroup_size <= 32 {
        context.load_binding(StorageKind::Input, IoVariable::SubgroupLaneId as i32)
    } else {
        let lane = context.load_binding(StorageKind::Input, IoVariable::SubgroupLaneId as i32);
        context.bitwise_and(lane, emitter_context::const_val(0x1f))
    }
}

fn emit_load_subgroup_mask(context: &mut EmitterContext, io_variable: IoVariable) -> Operand {
    let subgroup_size = context.gpu_accessor().query_host_subgroup_size();

    if subgroup_size <= 32 {
        context.load_binding_1(
            StorageKind::Input,
            io_variable as i32,
            emitter_context::const_val(0),
        )
    } else if subgroup_size == 64 {
        let lane_id = context.load_binding(StorageKind::Input, IoVariable::SubgroupLaneId as i32);
        let low = context.load_binding_1(
            StorageKind::Input,
            io_variable as i32,
            emitter_context::const_val(0),
        );
        let high = context.load_binding_1(
            StorageKind::Input,
            io_variable as i32,
            emitter_context::const_val(1),
        );
        let sel = context.bitwise_and(lane_id, emitter_context::const_val(32));
        context.conditional_select(sel, high, low)
    } else {
        let lane_id = context.load_binding(StorageKind::Input, IoVariable::SubgroupLaneId as i32);
        let element = context.shift_right_u32(lane_id, emitter_context::const_val(5));

        let mut res = context.load_binding_1(
            StorageKind::Input,
            io_variable as i32,
            emitter_context::const_val(0),
        );

        let v1 = context.load_binding_1(
            StorageKind::Input,
            io_variable as i32,
            emitter_context::const_val(1),
        );
        let cmp1 = context.i_compare_equal(element, emitter_context::const_val(1));
        res = context.conditional_select(cmp1, v1, res);

        let v2 = context.load_binding_1(
            StorageKind::Input,
            io_variable as i32,
            emitter_context::const_val(2),
        );
        let cmp2 = context.i_compare_equal(element, emitter_context::const_val(2));
        res = context.conditional_select(cmp2, v2, res);

        let v3 = context.load_binding_1(
            StorageKind::Input,
            io_variable as i32,
            emitter_context::const_val(3),
        );
        let cmp3 = context.i_compare_equal(element, emitter_context::const_val(3));
        res = context.conditional_select(cmp3, v3, res);

        res
    }
}

// -----------------------------------------------------------------------
// SEL variants
// -----------------------------------------------------------------------

/// SEL (register sources).
pub fn sel_r(context: &mut EmitterContext) {
    let op = unsafe { context.get_op::<InstSelR>() };
    let src_a = get_src_reg(context, op.src_a() as i32, false);
    let src_b = get_src_reg(context, op.src_b() as i32, false);
    let src_pred = get_predicate(context, op.src_pred() as i32, op.src_pred_inv());
    emit_sel(context, src_a, src_b, src_pred, op.dest() as i32);
}

/// SEL (immediate source).
pub fn sel_i(context: &mut EmitterContext) {
    let op = unsafe { context.get_op::<InstSelI>() };
    let src_a = get_src_reg(context, op.src_a() as i32, false);
    let src_b = get_src_imm(context, imm20_to_sint(op.imm20() as i32), false);
    let src_pred = get_predicate(context, op.src_pred() as i32, op.src_pred_inv());
    emit_sel(context, src_a, src_b, src_pred, op.dest() as i32);
}

/// SEL (constant-buffer source).
pub fn sel_c(context: &mut EmitterContext) {
    let op = unsafe { context.get_op::<InstSelC>() };
    let src_a = get_src_reg(context, op.src_a() as i32, false);
    let src_b = get_src_cbuf(
        context,
        op.cbuf_slot() as i32,
        op.cbuf_offset() as i32,
        false,
    );
    let src_pred = get_predicate(context, op.src_pred() as i32, op.src_pred_inv());
    emit_sel(context, src_a, src_b, src_pred, op.dest() as i32);
}

// -----------------------------------------------------------------------
// Private helpers
// -----------------------------------------------------------------------

pub(crate) fn emit_r2p(
    context: &mut EmitterContext,
    value: Operand,
    mask: Operand,
    byte_sel: ByteSel,
    ccpr: bool,
) {
    let count = if ccpr {
        register_consts::FLAGS_COUNT
    } else {
        register_consts::PREDS_COUNT
    };
    let reg_type = if ccpr {
        RegisterType::Flag
    } else {
        RegisterType::Predicate
    };
    let shift = (byte_sel as i32) * 8;

    for bit in 0..count as i32 {
        let flag = emitter_context::register(bit, reg_type);
        let mask_test = {
            let and = context.bitwise_and(mask, emitter_context::const_val(1 << bit));
            context.i_compare_not_equal(and, emitter_context::const_val(0))
        };
        let value_test = {
            let and = context.bitwise_and(value, emitter_context::const_val(1 << (bit + shift)));
            context.i_compare_not_equal(and, emitter_context::const_val(0))
        };
        let res = context.conditional_select(mask_test, value_test, flag);
        context.copy_to(flag, res);
    }
}

fn emit_sel(
    context: &mut EmitterContext,
    src_a: Operand,
    src_b: Operand,
    src_pred: Operand,
    rd: i32,
) {
    let res = context.conditional_select(src_pred, src_a, src_b);
    context.copy_to(get_dest(rd), res);
}
