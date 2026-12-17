// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! Tests for translation module.

use crate::intermediate_repr::{BasicBlockFrequency, Comparison, OperandType};
use crate::translation::EmitterContext;

#[test]
fn empty_context() {
    let ctx = EmitterContext::new();
    assert_eq!(ctx.operand_count(), 0);
    assert_eq!(ctx.operation_count(), 0);
    assert_eq!(ctx.block_count(), 0);
    assert_eq!(ctx.locals_count(), 0);
}

#[test]
fn simple_add() {
    let mut ctx = EmitterContext::new();
    let a = ctx.const_i32(10);
    let b = ctx.const_i32(20);
    let result = ctx.add(a, b);

    // Should have created: 2 constants + 1 local (dest) = 3 operands.
    assert_eq!(ctx.operand_count(), 3);
    // One operation (Add).
    assert_eq!(ctx.operation_count(), 1);
    // Auto-created a block.
    assert_eq!(ctx.block_count(), 1);
    // Result is the destination local.
    assert!(!result.is_none());
    assert_eq!(ctx.operand(result).ty, OperandType::I32);
}

#[test]
fn arithmetic_chain() {
    let mut ctx = EmitterContext::new();
    let a = ctx.const_i64(100);
    let b = ctx.const_i64(200);
    let sum = ctx.add(a, b);
    let c = ctx.const_i64(3);
    let product = ctx.multiply(sum, c);
    let d = ctx.const_i64(50);
    let final_val = ctx.subtract(product, d);

    // 4 constants + 3 locals = 7 operands.
    assert_eq!(ctx.operand_count(), 7);
    // 3 operations (add, mul, sub).
    assert_eq!(ctx.operation_count(), 3);
    assert_eq!(ctx.operand(final_val).ty, OperandType::I64);
}

#[test]
fn bitwise_ops() {
    let mut ctx = EmitterContext::new();
    let a = ctx.const_i32(0xFF);
    let b = ctx.const_i32(0x0F);
    let _and = ctx.bitwise_and(a, b);
    let _or = ctx.bitwise_or(a, b);
    let _xor = ctx.bitwise_exclusive_or(a, b);
    let _not = ctx.bitwise_not(a);

    assert_eq!(ctx.operation_count(), 4);
}

#[test]
fn shift_ops() {
    let mut ctx = EmitterContext::new();
    let val = ctx.const_i32(0x80);
    let shift = ctx.const_i32(2);
    let _shl = ctx.shift_left(val, shift);
    let _shr = ctx.shift_right_ui(val, shift);
    let _sar = ctx.shift_right_si(val, shift);
    let _ror = ctx.rotate_right(val, shift);

    assert_eq!(ctx.operation_count(), 4);
}

#[test]
fn compare_ops() {
    let mut ctx = EmitterContext::new();
    let a = ctx.const_i32(5);
    let b = ctx.const_i32(10);
    let eq = ctx.i_compare_equal(a, b);
    let ne = ctx.i_compare_not_equal(a, b);
    let gt = ctx.i_compare_greater(a, b);

    assert_eq!(ctx.operand(eq).ty, OperandType::I32);
    assert_eq!(ctx.operand(ne).ty, OperandType::I32);
    assert_eq!(ctx.operand(gt).ty, OperandType::I32);
    // Each compare creates a const (comparison enum) + local dest = 2,
    // plus the compare operation itself. 3 compares + 2 initial consts.
    assert_eq!(ctx.operation_count(), 3);
}

#[test]
fn conversion_ops() {
    let mut ctx = EmitterContext::new();
    let i64_val = ctx.const_i64(42);
    let i32_val = ctx.convert_i64_to_i32(i64_val);
    assert_eq!(ctx.operand(i32_val).ty, OperandType::I32);

    let _fp = ctx.convert_to_fp(OperandType::FP64, i32_val);
    assert_eq!(ctx.operation_count(), 2);
}

#[test]
fn extension_ops() {
    let mut ctx = EmitterContext::new();
    let val = ctx.const_i32(0x80);
    let _se8 = ctx.sign_extend8(OperandType::I32, val);
    let _se16 = ctx.sign_extend16(OperandType::I32, val);
    let _se32 = ctx.sign_extend32(OperandType::I64, val);
    let _ze8 = ctx.zero_extend8(OperandType::I32, val);
    let _ze16 = ctx.zero_extend16(OperandType::I32, val);
    let _ze32 = ctx.zero_extend32(OperandType::I64, val);

    assert_eq!(ctx.operation_count(), 6);
}

#[test]
fn copy_and_select() {
    let mut ctx = EmitterContext::new();
    let a = ctx.const_i32(1);
    let b = ctx.const_i32(2);
    let c = ctx.const_i32(3);
    let _cp = ctx.copy(a);
    let _sel = ctx.conditional_select(a, b, c);

    assert_eq!(ctx.operation_count(), 2);
}

#[test]
fn memory_ops() {
    let mut ctx = EmitterContext::new();
    let addr = ctx.const_i64(0x1000);
    let _ld = ctx.load(OperandType::I32, addr);
    let _ld16 = ctx.load16(addr);
    let _ld8 = ctx.load8(addr);
    let val = ctx.const_i32(42);
    ctx.store(addr, val);
    ctx.store16(addr, val);
    ctx.store8(addr, val);
    ctx.memory_barrier();

    assert_eq!(ctx.operation_count(), 7);
}

#[test]
fn branch_and_label() {
    let mut ctx = EmitterContext::new();
    let lbl = ctx.label();

    let a = ctx.const_i32(1);
    let b = ctx.const_i32(0);
    ctx.branch_if(
        lbl,
        a,
        b,
        Comparison::NotEqual,
        BasicBlockFrequency::Default,
    );

    // After branch_if, we need a new block for fall-through.
    let c = ctx.const_i32(99);
    let _d = ctx.add(c, c);

    ctx.mark_label(lbl, BasicBlockFrequency::Default);
    let e = ctx.const_i32(50);
    let _f = ctx.add(e, e);

    // Should have at least 3 blocks: initial, fall-through, label target.
    assert!(ctx.block_count() >= 3);
}

#[test]
fn unconditional_branch() {
    let mut ctx = EmitterContext::new();
    let lbl = ctx.label();
    ctx.branch(lbl);

    // Code after unconditional branch goes in a new block.
    let a = ctx.const_i32(1);
    let _b = ctx.add(a, a);

    ctx.mark_label(lbl, BasicBlockFrequency::Default);

    assert!(ctx.block_count() >= 2);
}

#[test]
fn branch_if_true_false() {
    let mut ctx = EmitterContext::new();
    let lbl_true = ctx.label();
    let lbl_false = ctx.label();

    let val = ctx.const_i32(1);
    ctx.branch_if_true(lbl_true, val, BasicBlockFrequency::Default);
    ctx.branch_if_false(lbl_false, val, BasicBlockFrequency::Default);

    ctx.mark_label(lbl_true, BasicBlockFrequency::Default);
    ctx.mark_label(lbl_false, BasicBlockFrequency::Default);

    assert!(ctx.block_count() >= 3);
}

#[test]
fn call_and_return() {
    let mut ctx = EmitterContext::new();
    let addr = ctx.const_i64(0xDEAD);
    let arg1 = ctx.const_i32(1);
    let arg2 = ctx.const_i32(2);
    let _result = ctx.call(addr, OperandType::I32, &[arg1, arg2]);

    ctx.return_void();

    // call + return = 2 operations.
    assert_eq!(ctx.operation_count(), 2);
}

#[test]
fn vector_ops() {
    let mut ctx = EmitterContext::new();
    let _z = ctx.vector_zero();
    let _one = ctx.vector_one();
    let scalar = ctx.const_i32(42);
    let _vs = ctx.vector_create_scalar(scalar);

    assert_eq!(ctx.operation_count(), 3);
}

#[test]
fn allocate_local() {
    let mut ctx = EmitterContext::new();
    // Force block creation so we can allocate.
    let _ = ctx.const_i32(0);

    let l1 = ctx.allocate_local(OperandType::I32);
    let l2 = ctx.allocate_local(OperandType::I64);

    assert_eq!(ctx.locals_count(), 2);
    assert_eq!(ctx.operand(l1).get_local_number(), 1);
    assert_eq!(ctx.operand(l2).get_local_number(), 2);
}

#[test]
fn byte_swap_and_clz() {
    let mut ctx = EmitterContext::new();
    let v = ctx.const_i32(0x12345678);
    let _bs = ctx.byte_swap(v);
    let _clz = ctx.count_leading_zeros(v);

    assert_eq!(ctx.operation_count(), 2);
}

#[test]
fn compare_and_swap() {
    let mut ctx = EmitterContext::new();
    let addr = ctx.const_i64(0x1000);
    let expected = ctx.const_i32(1);
    let desired = ctx.const_i32(2);
    let _cas = ctx.compare_and_swap(addr, expected, desired);
    let _cas16 = ctx.compare_and_swap16(addr, expected, desired);
    let _cas8 = ctx.compare_and_swap8(addr, expected, desired);

    assert_eq!(ctx.operation_count(), 3);
}

#[test]
fn store_load_context() {
    let mut ctx = EmitterContext::new();
    ctx.store_to_context();
    // After store_to_context, needs_new_block is true.
    let _v = ctx.const_i32(1); // triggers new block
    ctx.load_from_context();

    assert_eq!(ctx.operation_count(), 2);
    assert!(ctx.block_count() >= 2);
}

#[test]
fn block_linking() {
    let mut ctx = EmitterContext::new();
    let a = ctx.const_i32(1);
    let _b = ctx.add(a, a);
    // First block has operations.

    let lbl = ctx.label();
    ctx.branch(lbl);
    ctx.mark_label(lbl, BasicBlockFrequency::Default);

    let c = ctx.const_i32(2);
    let _d = ctx.add(c, c);
    ctx.return_void();

    // Check first block exists and is linked.
    let first = ctx.first_block();
    assert!(!first.is_none());
    let fb = ctx.block(first);
    assert!(fb.successors_count() > 0);
}

#[test]
fn cold_block_frequency() {
    let mut ctx = EmitterContext::new();
    let lbl = ctx.label();
    let v = ctx.const_i32(0);
    ctx.branch_if_false(lbl, v, BasicBlockFrequency::Cold);

    let _a = ctx.const_i32(1);
    ctx.mark_label(lbl, BasicBlockFrequency::Cold);

    // Find the labeled block and verify its frequency.
    // The block after the branch_if_false (fall-through) should have cold freq.
    // Walk to find a cold block.
    let mut found_cold = false;
    let mut bid = ctx.first_block();
    while !bid.is_none() {
        if ctx.block(bid).frequency == BasicBlockFrequency::Cold {
            found_cold = true;
            break;
        }
        bid = ctx.block(bid).list_next;
    }
    assert!(found_cold, "should have at least one cold block");
}

// ===========================================================================
// ArmEmitterContext tests
// ===========================================================================

use crate::decoders::{Condition, InstName, OpCode, OpCodeAluImm};
use crate::state::Aarch32Mode;
use crate::translation::{ArmEmitterContext, CurrOp};

fn make_arm_ctx() -> ArmEmitterContext {
    ArmEmitterContext::new(0x1000, true, false, Aarch32Mode::User, false)
}

#[test]
fn arm_ctx_creation() {
    let ctx = make_arm_ctx();
    assert_eq!(ctx.entry_address, 0x1000);
    assert!(ctx.high_cq);
    assert!(!ctx.has_ptc);
    assert!(!ctx.is_single_step);
    assert!(ctx.curr_op.is_none());
}

#[test]
fn arm_ctx_get_label_caches() {
    let mut ctx = make_arm_ctx();
    let lbl1 = ctx.get_label(0x2000);
    let lbl2 = ctx.get_label(0x2000);
    assert_eq!(lbl1, lbl2);

    let lbl3 = ctx.get_label(0x3000);
    assert_ne!(lbl1, lbl3);
}

#[test]
fn arm_ctx_it_block() {
    let mut ctx = make_arm_ctx();
    assert!(!ctx.is_in_if_then_block());

    ctx.set_if_then_block_state(vec![Condition::Eq, Condition::Ne]);
    assert!(ctx.is_in_if_then_block());
    assert_eq!(ctx.current_if_then_block_cond(), Condition::Eq);

    ctx.advance_if_then_block_state();
    assert!(ctx.is_in_if_then_block());
    assert_eq!(ctx.current_if_then_block_cond(), Condition::Ne);

    ctx.advance_if_then_block_state();
    assert!(!ctx.is_in_if_then_block());
}

#[test]
fn arm_ctx_comparison_fusion_subs() {
    let mut ctx = make_arm_ctx();

    // SUBS X0, X0, #0 -- sf=1 op=1 S=1 shift=00 imm12=0 Rn=0 Rd=0
    let subs_op = OpCodeAluImm::create(InstName::Subs, 0x1000, 0xF100_0000);
    ctx.curr_op = Some(CurrOp::A64(subs_op));

    let a = ctx.ctx.const_i32(42);
    let b = ctx.ctx.const_i32(10);
    ctx.mark_comparison(a, b);
    ctx.mark_flag_set(crate::state::PState::VFlag);

    // Now try_get_comparison_result should succeed for Eq/Ne/etc.
    let result = ctx.try_get_comparison_result(Condition::Eq);
    assert!(result.is_some());

    let result_ne = ctx.try_get_comparison_result(Condition::Ne);
    assert!(result_ne.is_some());

    let result_ge = ctx.try_get_comparison_result(Condition::Ge);
    assert!(result_ge.is_some());
}

#[test]
fn arm_ctx_comparison_fusion_invalidated() {
    let mut ctx = make_arm_ctx();

    // Set a SUBS as last compare.
    let subs_op = OpCodeAluImm::create(InstName::Subs, 0x1000, 0xF100_0000);
    ctx.curr_op = Some(CurrOp::A64(subs_op));
    let a = ctx.ctx.const_i32(42);
    let b = ctx.ctx.const_i32(10);
    ctx.mark_comparison(a, b);
    ctx.mark_flag_set(crate::state::PState::VFlag);

    // Now change curr_op to a different instruction (different address).
    let other_op = OpCode::undefined(0x1004, 0);
    ctx.curr_op = Some(CurrOp::A64(other_op));
    ctx.mark_flag_set(crate::state::PState::VFlag);

    // Fusion should fail because last_flag_set != last_compare.
    let result = ctx.try_get_comparison_result(Condition::Eq);
    assert!(result.is_none());
}

#[test]
fn arm_ctx_reset_block_state() {
    let mut ctx = make_arm_ctx();

    let subs_op = OpCodeAluImm::create(InstName::Subs, 0x1000, 0xF100_0000);
    ctx.curr_op = Some(CurrOp::A64(subs_op));
    let a = ctx.ctx.const_i32(1);
    let b = ctx.ctx.const_i32(2);
    ctx.mark_comparison(a, b);
    ctx.mark_flag_set(crate::state::PState::VFlag);

    ctx.reset_block_state();

    // Should fail - state was reset.
    let result = ctx.try_get_comparison_result(Condition::Eq);
    assert!(result.is_none());
}

#[test]
fn arm_ctx_qc_flag_no_pending() {
    let mut ctx = make_arm_ctx();
    // sync_qc_flag with no pending should be a no-op.
    let ops_before = ctx.ctx.operation_count();
    ctx.sync_qc_flag(true);
    assert_eq!(ctx.ctx.operation_count(), ops_before);
}

#[test]
fn arm_ctx_qc_flag_pending() {
    let mut ctx = make_arm_ctx();
    ctx.set_pending_qc_flag_sync();
    ctx.sync_qc_flag(true);
    // Should have generated IR operations for FPSR read/check/clear.
    assert!(ctx.ctx.operation_count() > 0);
}

#[test]
fn arm_ctx_delegates_to_emitter() {
    let mut ctx = make_arm_ctx();
    let a = ctx.ctx.const_i64(100);
    let b = ctx.ctx.const_i64(200);
    let sum = ctx.ctx.add(a, b);
    assert!(!sum.is_none());
    assert_eq!(ctx.ctx.operation_count(), 1);
}
