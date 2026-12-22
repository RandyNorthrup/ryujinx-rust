// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! Warp-level instruction emitters (FSWZADD, SHFL, VOTE).

#![allow(
    dead_code,
    unsafe_code,
    missing_docs,
    clippy::cast_possible_wrap,
    clippy::too_many_arguments,
    clippy::fn_params_excessive_bools,
    clippy::similar_names
)]

use crate::decoders::inst_decoders::{InstFswzadd, InstShfl, InstVote};
use crate::decoders::operand_enums::{ShflMode, VoteMode};
use crate::ir::IoVariable;
use crate::ir::register_consts;
use crate::ir::{Instruction, Operand, RegisterType, StorageKind};
use crate::translation::emitter_context::{self, EmitterContext};

use super::inst_emit_alu_helper::set_fp_zn_flags;
use super::inst_emit_helper::{get_dest, get_predicate, get_src_reg};

// =======================================================================
// FSWZADD (Floating-point Swizzle Add)
// =======================================================================

pub fn fswzadd(context: &mut EmitterContext) {
    let op = unsafe { context.get_op::<InstFswzadd>() };

    let src_a = get_src_reg(context, op.src_a() as i32, false);
    let src_b = get_src_reg(context, op.src_b() as i32, false);
    let dest = get_dest(op.dest() as i32);

    let res = context.fp_swizzle_add(src_a, src_b, op.pn_word() as i32);
    context.copy_to(dest, res);

    set_fp_zn_flags(context, dest, op.write_cc(), Instruction::FP32);
}

// =======================================================================
// SHFL (Warp Shuffle)
// =======================================================================

pub fn shfl(context: &mut EmitterContext) {
    let op = unsafe { context.get_op::<InstShfl>() };

    let pred = emitter_context::register(op.dest_pred() as i32, RegisterType::Predicate);

    let src_a = get_src_reg(context, op.src_a() as i32, false);

    let src_b = if op.b_fix_shfl() {
        emitter_context::const_val(op.src_b_imm() as i32)
    } else {
        get_src_reg(context, op.src_b() as i32, false)
    };

    let src_c = if op.c_fix_shfl() {
        emitter_context::const_val(op.src_c_imm() as i32)
    } else {
        get_src_reg(context, op.src_c() as i32, false)
    };

    let (res, valid) = match op.shfl_mode() {
        ShflMode::Idx => context.shuffle_valid(src_a, src_b, src_c),
        ShflMode::Up => context.shuffle_up_valid(src_a, src_b, src_c),
        ShflMode::Down => context.shuffle_down_valid(src_a, src_b, src_c),
        ShflMode::Bfly => context.shuffle_xor_valid(src_a, src_b, src_c),
    };

    context.copy_to(get_dest(op.dest() as i32), res);
    context.copy_to(pred, valid);
}

// =======================================================================
// VOTE (Warp Vote)
// =======================================================================

pub fn vote(context: &mut EmitterContext) {
    let op = unsafe { context.get_op::<InstVote>() };

    let pred = get_predicate(context, op.src_pred() as i32, op.src_pred_inv());
    let res = emit_vote(context, op.vote_mode(), pred);

    context.copy_to(
        emitter_context::register(op.vp_dest() as i32, RegisterType::Predicate),
        res,
    );

    if op.dest() as i32 != register_consts::REGISTER_ZERO_INDEX {
        let ballot_res = emit_ballot(context, pred);
        context.copy_to(get_dest(op.dest() as i32), ballot_res);
    }
}

pub(crate) fn emit_vote(
    context: &mut EmitterContext,
    vote_mode: VoteMode,
    pred: Operand,
) -> Operand {
    let subgroup_size = context.gpu_accessor().query_host_subgroup_size();

    if subgroup_size <= 32 {
        return match vote_mode {
            VoteMode::All => context.vote_all(pred),
            VoteMode::Any => context.vote_any(pred),
            VoteMode::Eq => context.vote_all_equal(pred),
            VoteMode::Unknown(v) => {
                context.log(&format!("Unsupported vote mode {v:#x}."));
                context.vote_all(pred)
            }
        };
    }

    // Emulate vote with ballot masks when subgroup size != 32.
    let ballot_mask = emit_ballot(context, pred);

    let all_true = |ctx: &mut EmitterContext| -> Operand {
        let true_ballot = emit_ballot(ctx, emitter_context::const_val(emitter_context::IR_TRUE));
        ctx.i_compare_equal(ballot_mask, true_ballot)
    };

    match vote_mode {
        VoteMode::All => all_true(context),
        VoteMode::Any => context.i_compare_not_equal(ballot_mask, emitter_context::const_val(0)),
        VoteMode::Eq => {
            let at = all_true(context);
            let is_zero = context.i_compare_equal(ballot_mask, emitter_context::const_val(0));
            context.bitwise_or(at, is_zero)
        }
        VoteMode::Unknown(v) => {
            context.log(&format!("Unsupported vote mode {v:#x}."));
            all_true(context)
        }
    }
}

pub(crate) fn emit_ballot(context: &mut EmitterContext, pred: Operand) -> Operand {
    let subgroup_size = context.gpu_accessor().query_host_subgroup_size();

    if subgroup_size <= 32 {
        context.ballot(pred, 0)
    } else if subgroup_size == 64 {
        // NOTE: [upstream] Add support for vector destination and do that with a single operation.
        let lane_id = context.load_binding(StorageKind::Input, IoVariable::SubgroupLaneId as i32);
        let low = context.ballot(pred, 0);
        let high = context.ballot(pred, 1);
        let cond = context.bitwise_and(lane_id, emitter_context::const_val(32));
        context.conditional_select(cond, high, low)
    } else {
        // NOTE: [upstream] Add support for vector destination and do that with a single operation.
        let lane_id = context.load_binding(StorageKind::Input, IoVariable::SubgroupLaneId as i32);
        let element = context.shift_right_u32(lane_id, emitter_context::const_val(5));

        let mut res = context.ballot(pred, 0);
        let cmp1 = context.i_compare_equal(element, emitter_context::const_val(1));
        let bal1 = context.ballot(pred, 1);
        res = context.conditional_select(cmp1, bal1, res);
        let cmp2 = context.i_compare_equal(element, emitter_context::const_val(2));
        let bal2 = context.ballot(pred, 2);
        res = context.conditional_select(cmp2, bal2, res);
        let cmp3 = context.i_compare_equal(element, emitter_context::const_val(3));
        let bal3 = context.ballot(pred, 3);
        res = context.conditional_select(cmp3, bal3, res);
        res
    }
}
