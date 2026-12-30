// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! Flow control instruction emitters (BRA, BRX, CAL, EXIT, KIL, etc.).

#![allow(
    dead_code,
    unsafe_code,
    missing_docs,
    clippy::cast_possible_wrap,
    clippy::too_many_arguments,
    clippy::fn_params_excessive_bools,
    clippy::similar_names,
    clippy::cast_possible_truncation,
    clippy::missing_panics_doc
)]

use crate::decoders::decoded_program::FunctionType;
use crate::decoders::inst_decoders::{
    InstBra, InstBrk, InstBrx, InstCal, InstConditional, InstCont, InstExit, InstKil, InstPbk,
    InstPcnt, InstRet, InstSsy, InstSync,
};
use crate::decoders::operand_enums::Ccc;
use crate::ir::register_consts;
use crate::ir::{Operand, RegisterType};
use crate::translation::emitter_context::{self, EmitterContext};

use super::inst_emit_condition_code::{get_condition, get_condition_with_default};
use super::inst_emit_helper::get_src_reg;

// =======================================================================
// BRA (unconditional / conditional branch)
// =======================================================================

pub fn bra(context: &mut EmitterContext) {
    let _op = unsafe { context.get_op::<InstBra>() };

    let block = context.curr_block.as_ref().expect("no current block");
    let last_succ = *block
        .successors
        .last()
        .expect("BRA block has no successors");
    let target_addr = context.get_block_address(last_succ);

    emit_branch(context, target_addr);
}

// =======================================================================
// BRK (break out of loop)
// =======================================================================

pub fn brk(context: &mut EmitterContext) {
    let _op = unsafe { context.get_op::<InstBrk>() };

    emit_brk_cont_sync(context);
}

// =======================================================================
// BRX (indirect branch)
// =======================================================================

pub fn brx(context: &mut EmitterContext) {
    let op = unsafe { context.get_op::<InstBrx>() };
    let curr_op = context.curr_op;

    let block = context.curr_block.as_ref().expect("no current block");
    let has_next = block.has_next();
    let start_index = usize::from(has_next);

    if block.successors.len() <= start_index {
        context.log(&format!(
            "Failed to find targets for BRX instruction at 0x{:X}.",
            curr_op.address
        ));
        return;
    }

    let offset = curr_op.get_absolute_address() as i32;
    let src_a = get_src_reg(context, op.src_a() as i32, false);
    let address = context.i_add(src_a, emitter_context::const_val(offset));

    // Collect successor info (index, address) sorted by address.
    let block = context.curr_block.as_ref().expect("no current block");
    let total = block.successors.len() - start_index;
    let target_indices: Vec<usize> = block.successors[start_index..].to_vec();

    // Resolve addresses.
    let mut targets: Vec<(usize, u64)> = target_indices
        .iter()
        .map(|&idx| (idx, context.get_block_address(idx)))
        .collect();
    targets.sort_by_key(|t| t.1);

    // Check if all targets have single predecessor and are forward.
    let block = context.curr_block.as_ref().expect("no current block");
    let curr_addr = block.address;
    let mut all_single_pred = true;
    for (i, &(idx, addr)) in targets.iter().enumerate() {
        if i + 1 < total {
            let pred_count = context.get_block_predecessor_count(idx);
            if pred_count > 1 || addr <= curr_addr {
                all_single_pred = false;
                break;
            }
        }
    }

    if all_single_pred {
        // Chain blocks: each target checks if BRX address matches.
        let mut prev_addr: Option<u64> = None;
        let first_addr = targets[0].1;

        for &(_, addr) in &targets {
            if let Some(p) = prev_addr {
                if p != addr {
                    let next_addr = addr;
                    context.set_brx_target(p, address, p as i32, next_addr);
                }
            }
            prev_addr = Some(addr);
        }

        let lbl = context.get_label(first_addr);
        context.branch(lbl);
    } else {
        // Emit branches sequentially (descending by address).
        targets.sort_by_key(|t| std::cmp::Reverse(t.1));
        let mut last_addr = u64::MAX;
        let mut count = 0;

        for &(_, addr) in &targets {
            let lbl = context.get_label(addr);
            count += 1;

            if count < total {
                if addr != last_addr {
                    let cmp =
                        context.i_compare_equal(address, emitter_context::const_val(addr as i32));
                    context.branch_if_true(lbl, cmp);
                }
                last_addr = addr;
            } else {
                context.branch(lbl);
            }
        }
    }
}

// =======================================================================
// CAL (function call)
// =======================================================================

pub fn cal(context: &mut EmitterContext) {
    let _op = unsafe { context.get_op::<InstCal>() };
    let target = context.curr_op.get_absolute_address();

    if let Some((function_type, id)) = context.call_target(target) {
        match function_type {
            FunctionType::User => {
                context.call(id, false, &[]);
            }
            FunctionType::BuiltInFsiBegin => context.fsi_begin(),
            FunctionType::BuiltInFsiEnd => context.fsi_end(),
            FunctionType::Unused => {}
        }
    }
}

// =======================================================================
// CONT (continue loop)
// =======================================================================

pub fn cont(context: &mut EmitterContext) {
    let _op = unsafe { context.get_op::<InstCont>() };

    emit_brk_cont_sync(context);
}

// =======================================================================
// EXIT (return from main)
// =======================================================================

pub fn exit(context: &mut EmitterContext) {
    let op = unsafe { context.get_op::<InstExit>() };

    if context.is_non_main {
        context.log("Invalid exit on non-main function.");
        return;
    }

    if op.ccc() == Ccc::T {
        if context.prepare_for_return() {
            context.return_void();
        }
    } else {
        let cond = get_condition_with_default(context, op.ccc(), emitter_context::IR_FALSE);

        // Skip if condition is constant false.
        if cond == emitter_context::const_val(emitter_context::IR_FALSE) {
            return;
        }

        let lbl_skip = emitter_context::label();
        context.branch_if_false(lbl_skip, cond);

        if context.prepare_for_return() {
            context.return_void();
        }

        context.mark_label(lbl_skip);
    }
}

// =======================================================================
// KIL (discard fragment)
// =======================================================================

pub fn kil(context: &mut EmitterContext) {
    let op = unsafe { context.get_op::<InstKil>() };

    if op.pred() as i32 == register_consts::PREDICATE_TRUE_INDEX && !op.pred_inv() {
        context.discard();
    } else {
        context.discard_conditional();
    }
}

// =======================================================================
// PBK (pre-break)
// =======================================================================

pub fn pbk(context: &mut EmitterContext) {
    let _op = unsafe { context.get_op::<InstPbk>() };

    emit_pbk_pcnt_ssy(context);
}

// =======================================================================
// PCNT (pre-continue)
// =======================================================================

pub fn pcnt(context: &mut EmitterContext) {
    let _op = unsafe { context.get_op::<InstPcnt>() };

    emit_pbk_pcnt_ssy(context);
}

// =======================================================================
// RET (return from function)
// =======================================================================

pub fn ret(context: &mut EmitterContext) {
    let _op = unsafe { context.get_op::<InstRet>() };

    if context.is_non_main {
        context.return_void();
    } else {
        context.log("Invalid return on main function.");
    }
}

// =======================================================================
// SSY (set synchronization point)
// =======================================================================

pub fn ssy(context: &mut EmitterContext) {
    let _op = unsafe { context.get_op::<InstSsy>() };

    emit_pbk_pcnt_ssy(context);
}

// =======================================================================
// SYNC (synchronize)
// =======================================================================

pub fn sync(context: &mut EmitterContext) {
    let _op = unsafe { context.get_op::<InstSync>() };

    emit_brk_cont_sync(context);
}

// =======================================================================
// Private helpers
// =======================================================================

fn emit_pbk_pcnt_ssy(context: &mut EmitterContext) {
    let curr_addr = context.curr_op.address;

    // C# `EmitPbkPcntSsy`: each consumer's shared local receives the ordinal
    // id this push op has in that consumer's sync-target table. Sorted by
    // consumer index for deterministic output (C# iterates in dictionary
    // insertion order; the copies are independent).
    let mut consumers: Vec<(usize, Operand)> = {
        let block = context.curr_block.as_ref().expect("no current block");
        block
            .push_op_codes
            .iter()
            .find(|p| p.op.address == curr_addr)
            .expect("push op at the current SSY/PBK/PCNT address")
            .consumers
            .iter()
            .map(|(&k, &v)| (k, v))
            .collect()
    };
    consumers.sort_unstable_by_key(|&(k, _)| k);

    for (consumer_idx, local) in consumers {
        let sync_targets = context.get_block_sync_targets(consumer_idx);
        let st = sync_targets
            .get(&curr_addr)
            .expect("consumer block has a sync target for this push op");
        let id = i32::try_from(st.push_op_id).expect("push op id fits in i32");
        context.copy_to(local, emitter_context::const_val(id));
    }
}

fn emit_brk_cont_sync(context: &mut EmitterContext) {
    let targets = {
        let block = context.curr_block.as_ref().expect("no current block");
        block.sync_targets.clone()
    };

    if targets.len() == 1 {
        // C#: with only one target the SSY/PBK is basically a branch.
        let target = targets.values().next().expect("must have one target");
        let push_op = context.get_push_op(target.push_block, target.push_op_index);
        emit_branch(context, push_op.get_absolute_address());
    } else {
        // C#: compare the shared consumer local against each push op's
        // ordinal id and branch to the matching target. Sorted by id, which
        // reproduces the C# dictionary insertion order (ids are assigned
        // from `SyncTargets.Count` at insertion).
        let mut ordered: Vec<_> = targets.values().copied().collect();
        ordered.sort_unstable_by_key(|t| t.push_op_id);

        let curr_block_index = context.curr_block_index;
        for target in ordered {
            let push_op = context.get_push_op(target.push_block, target.push_op_index);
            let lbl = context.get_label(push_op.get_absolute_address());
            let local = context
                .get_push_op_consumer_local(
                    target.push_block,
                    target.push_op_index,
                    curr_block_index,
                )
                .expect("push op records this block as a consumer");
            let id = i32::try_from(target.push_op_id).expect("push op id fits in i32");
            let cond = context.i_compare_equal(local, emitter_context::const_val(id));
            context.branch_if_true(lbl, cond);
        }
    }
}

fn emit_branch(context: &mut EmitterContext, address: u64) {
    let op = context.curr_op;
    let op_cond = InstConditional::new(op.raw_op_code);

    // If branching to the next instruction, the branch is useless.
    if address == op.address + 8 {
        return;
    }

    let lbl = context.get_label(address);

    let mut pred = emitter_context::register(op_cond.pred() as i32, RegisterType::Predicate);

    if op_cond.ccc() != Ccc::T {
        let cond = get_condition(context, op_cond.ccc());

        if op_cond.pred() as i32 == register_consts::PREDICATE_TRUE_INDEX {
            pred = cond;
        } else if op_cond.pred_inv() {
            let not_pred = context.bitwise_not(pred);
            pred = context.bitwise_and(not_pred, cond);
        } else {
            pred = context.bitwise_and(pred, cond);
        }

        context.branch_if_true(lbl, pred);
    } else if op_cond.pred() as i32 == register_consts::PREDICATE_TRUE_INDEX {
        context.branch(lbl);
    } else if op_cond.pred_inv() {
        context.branch_if_false(lbl, pred);
    } else {
        context.branch_if_true(lbl, pred);
    }
}
