// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! Tests for instruction emitter helpers.

use crate::decoders::{
    Condition, InstName, IntType, OpCode32, OpCode32AluBf, OpCode32AluImm, OpCode32AluImm16,
    OpCode32AluMla, OpCode32AluReg, OpCode32AluRsImm, OpCode32AluUmull, OpCode32AluUx,
    OpCode32BImm, OpCode32BReg, OpCode32Sat, OpCode32Sat16, OpCodeAluBinary, OpCodeBfm,
    OpCodeCcmpImm, OpCodeCcmpReg, OpCodeCsel, OpCodeMov, OpCodeMul, OpCodeT16BImmCmp,
    OpCodeT16IfThen, ShiftType,
};
use crate::instructions::{
    decode_imm_shift,
    emit_adc,
    emit_adc_32,
    emit_adcs,
    emit_add,
    // alu32
    emit_add_32,
    emit_adds,
    emit_adds_c_check,
    emit_and,
    emit_and_32,
    emit_ands,
    emit_asrv,
    emit_b,
    // flow32
    emit_b_32,
    emit_b_cond,
    emit_bfc_32,
    emit_bfi_32,
    // bfm
    emit_bfm,
    emit_bic,
    emit_bic_32,
    emit_bics,
    emit_bl,
    emit_bl_32,
    emit_blr,
    emit_blx_32,
    emit_blxr_32,
    emit_br,
    emit_bx_32,
    emit_bx_write_pc,
    emit_call,
    emit_call_depth_check_and_increment,
    emit_cbnz,
    emit_cbnz_32,
    emit_cbz,
    emit_cbz_32,
    // ccmp
    emit_ccmn,
    emit_ccmp,
    emit_cls,
    emit_clz,
    emit_clz_32,
    emit_cmn_32,
    emit_cmp_32,
    emit_cond_branch,
    // csel
    emit_csel,
    emit_csinc,
    emit_csinv,
    emit_csneg,
    emit_eon,
    emit_eor,
    emit_eor_32,
    emit_extr,
    emit_generic_alu_store_a32,
    emit_if_helper,
    emit_it_32,
    emit_lslv,
    emit_lsrv,
    // mul
    emit_madd,
    // mul32
    emit_mla_32,
    emit_mls_32,
    emit_mov_32,
    // move
    emit_movk,
    emit_movn,
    emit_movt_32,
    emit_movz,
    emit_msub,
    emit_mul_32,
    emit_mvn_32,
    emit_nz_flags_check,
    emit_orn,
    emit_orn_32,
    emit_orr,
    emit_orr_32,
    emit_pkh_32,
    emit_qadd16_32,
    emit_rbit,
    emit_rbit_32,
    emit_ret,
    emit_return,
    emit_rev_32,
    emit_rev16,
    emit_rev16_32,
    emit_rev32,
    emit_rev64,
    emit_reverse_bits_32,
    emit_reverse_bytes_16_32,
    emit_reverse_bytes_16_64,
    emit_revsh_32,
    emit_rorv,
    emit_rsb_32,
    emit_rsc_32,
    emit_sadd8_32,
    emit_sbc,
    emit_sbc_32,
    emit_sbcs,
    emit_sbfm,
    emit_sbfx_32,
    // div
    emit_sdiv,
    emit_sdiv_32,
    emit_sel_32,
    emit_shadd8_32,
    emit_shsub8_32,
    emit_smaddl,
    emit_smla_hh_32,
    emit_smlal_32,
    emit_smlal_hh_32,
    emit_smlaw_h_32,
    emit_smmla_32,
    emit_smmls_32,
    emit_smmul_32,
    emit_smsubl,
    emit_smul_hh_32,
    emit_smulh,
    emit_smull_32,
    emit_smulw_h_32,
    emit_ssat_32,
    emit_ssat16_32,
    emit_ssub8_32,
    emit_sub,
    emit_sub_32,
    emit_subs,
    emit_subs_c_check,
    emit_sxtb_32,
    emit_sxtb16_32,
    emit_sxth_32,
    emit_tbnz,
    emit_tbz,
    emit_teq_32,
    emit_tst_32,
    emit_uadd8_32,
    emit_ubfm,
    emit_ubfx_32,
    emit_udiv,
    emit_udiv_32,
    emit_uhadd8_32,
    emit_uhsub8_32,
    emit_umaal_32,
    emit_umaddl,
    emit_umlal_32,
    emit_umsubl,
    emit_umulh,
    emit_umull_32,
    emit_uqadd8_32,
    emit_uqadd16_32,
    emit_uqsub8_32,
    emit_uqsub16_32,
    emit_usat_32,
    emit_usat16_32,
    emit_usub8_32,
    emit_uxtb_32,
    emit_uxtb16_32,
    emit_uxth_32,
    emit_virtual_call,
    emit_virtual_jump,
    get_alu_m,
    get_alu_n,
    get_banked_register_alias,
    get_cond_true,
    get_extended_m,
    get_flag,
    get_fp_flag,
    get_int_a32,
    get_int_or_sp,
    get_int_or_zr,
    get_register_alias,
    get_vec,
    set_alu_d,
    set_alu_d_or_zr,
    set_flag,
    set_int_or_zr,
    should_set_flags,
};
use crate::intermediate_repr::OperandType;
use crate::state::{Aarch32Mode, FpState, PState, RegisterAlias, RegisterConsts};
use crate::translation::{ArmEmitterContext, CurrOp};

fn make_a64_ctx() -> ArmEmitterContext {
    let mut ctx = ArmEmitterContext::new(0x1000, true, false, Aarch32Mode::User, false);
    // Set a 64-bit A64 opcode as current.
    use crate::decoders::OpCodeAluImm;
    let op = OpCodeAluImm::create(InstName::Add, 0x1000, 0x9100_0000); // ADD X0, X0, #0
    ctx.curr_op = Some(CurrOp::A64(op));
    ctx
}

fn make_a64_ctx_32() -> ArmEmitterContext {
    let mut ctx = ArmEmitterContext::new(0x1000, true, false, Aarch32Mode::User, false);
    // Set a 32-bit A64 opcode.
    use crate::decoders::OpCodeAluImm;
    let op = OpCodeAluImm::create(InstName::Add, 0x1000, 0x1100_0000); // ADD W0, W0, #0
    ctx.curr_op = Some(CurrOp::A64(op));
    ctx
}

fn make_a32_ctx() -> ArmEmitterContext {
    let mut ctx = ArmEmitterContext::new(0x1000, true, false, Aarch32Mode::User, false);
    let op = OpCode32::create(InstName::Nop, 0x1000, 0xE320_F000);
    ctx.curr_op = Some(CurrOp::A32(op));
    ctx
}

// -- A64 GP tests --

#[test]
fn get_int_or_zr_returns_zero_for_zr_64bit() {
    let mut ctx = make_a64_ctx();
    let result = get_int_or_zr(&mut ctx, RegisterConsts::ZERO_INDEX);
    let op = ctx.ctx.operand(result);
    // Should be a constant zero of I64 type.
    assert_eq!(op.ty, OperandType::I64);
}

#[test]
fn get_int_or_zr_returns_zero_for_zr_32bit() {
    let mut ctx = make_a64_ctx_32();
    let result = get_int_or_zr(&mut ctx, RegisterConsts::ZERO_INDEX);
    let op = ctx.ctx.operand(result);
    assert_eq!(op.ty, OperandType::I32);
}

#[test]
fn get_int_or_zr_reads_register_for_non_zr() {
    let mut ctx = make_a64_ctx();
    let result = get_int_or_zr(&mut ctx, 5);
    // Should be a register operand.
    assert!(!result.is_none());
}

#[test]
fn set_int_or_zr_discards_for_zr() {
    let mut ctx = make_a64_ctx();
    let val = ctx.ctx.const_i64(42);
    let ops_before = ctx.ctx.operation_count();
    set_int_or_zr(&mut ctx, RegisterConsts::ZERO_INDEX, val);
    // No new operations should be generated.
    assert_eq!(ctx.ctx.operation_count(), ops_before);
}

#[test]
fn get_int_or_sp_truncates_for_32bit() {
    let mut ctx = make_a64_ctx_32();
    let result = get_int_or_sp(&mut ctx, 5);
    // Should generate a ConvertI64ToI32 operation.
    assert_eq!(ctx.ctx.operation_count(), 1);
    assert!(!result.is_none());
}

#[test]
fn get_int_or_sp_no_truncate_for_64bit() {
    let mut ctx = make_a64_ctx();
    let _result = get_int_or_sp(&mut ctx, 5);
    // No conversion needed for 64-bit.
    assert_eq!(ctx.ctx.operation_count(), 0);
}

// -- A32 GP tests --

#[test]
fn get_int_a32_returns_pc_const() {
    let mut ctx = make_a32_ctx();
    let result = get_int_a32(&mut ctx, RegisterAlias::AARCH32_PC);
    let op = ctx.ctx.operand(result);
    assert_eq!(op.ty, OperandType::I32);
}

#[test]
fn get_int_a32_returns_register_for_non_pc() {
    let mut ctx = make_a32_ctx();
    let _result = get_int_a32(&mut ctx, 5);
    // Should be register access, no operations generated.
    assert_eq!(ctx.ctx.operation_count(), 0);
}

#[test]
fn alu_store_a32_pc_with_flags_emits_branch_not_panic() {
    // Regression: a flag-setting write to PC (the `SUBS PC, LR` exception-return
    // idiom) must emit a BX-style PC write, not panic. It previously hit
    // `unimplemented!("A32 ALU store to PC with flags ...")`.
    let mut ctx = make_a32_ctx();
    let target = ctx.ctx.const_i32(0x2000);
    emit_generic_alu_store_a32(&mut ctx, RegisterAlias::AARCH32_PC, true, target);
    // The PC write expands into flag/mask/jump operations.
    assert!(ctx.ctx.operation_count() > 0);
}

// -- Flag tests --

#[test]
fn get_flag_returns_i32_register() {
    let mut ctx = make_a64_ctx();
    let flag = get_flag(&mut ctx, PState::ZFlag);
    assert!(!flag.is_none());
}

#[test]
fn set_flag_generates_copy() {
    let mut ctx = make_a64_ctx();
    let val = ctx.ctx.const_i32(1);
    set_flag(&mut ctx, PState::NFlag, val);
    // Should generate at least a Copy operation.
    assert!(ctx.ctx.operation_count() > 0);
}

#[test]
fn get_fp_flag_returns_i32_register() {
    let mut ctx = make_a64_ctx();
    let flag = get_fp_flag(&mut ctx, FpState::QcFlag);
    assert!(!flag.is_none());
}

// -- Vec tests --

#[test]
fn get_vec_returns_v128_register() {
    let mut ctx = make_a64_ctx();
    let reg = get_vec(&mut ctx, 3);
    let op = ctx.ctx.operand(reg);
    assert_eq!(op.ty, OperandType::V128);
}

// -- Extended M tests --

#[test]
fn get_extended_m_zero_extends() {
    let mut ctx = make_a64_ctx();
    let result = get_extended_m(&mut ctx, 5, IntType::UInt8);
    // Should generate register read + zero_extend8.
    assert!(ctx.ctx.operation_count() > 0);
    assert!(!result.is_none());
}

#[test]
fn get_extended_m_sign_extends() {
    let mut ctx = make_a64_ctx();
    let result = get_extended_m(&mut ctx, 5, IntType::Int16);
    assert!(ctx.ctx.operation_count() > 0);
    assert!(!result.is_none());
}

// -- Banked register tests --

#[test]
fn register_alias_passthrough_low() {
    assert_eq!(get_register_alias(Aarch32Mode::User, 0), 0);
    assert_eq!(get_register_alias(Aarch32Mode::User, 7), 7);
    assert_eq!(get_register_alias(Aarch32Mode::Fiq, 3), 3);
}

#[test]
fn register_alias_banked_fiq() {
    assert_eq!(
        get_register_alias(Aarch32Mode::Fiq, 8),
        RegisterAlias::R8_FIQ
    );
    assert_eq!(
        get_register_alias(Aarch32Mode::Fiq, 12),
        RegisterAlias::R12_FIQ
    );
    assert_eq!(
        get_register_alias(Aarch32Mode::Fiq, 13),
        RegisterAlias::SP_FIQ
    );
    assert_eq!(
        get_register_alias(Aarch32Mode::Fiq, 14),
        RegisterAlias::LR_FIQ
    );
}

#[test]
fn register_alias_banked_user() {
    assert_eq!(
        get_register_alias(Aarch32Mode::User, 8),
        RegisterAlias::R8_USR
    );
    assert_eq!(
        get_register_alias(Aarch32Mode::User, 13),
        RegisterAlias::SP_USR
    );
    assert_eq!(
        get_register_alias(Aarch32Mode::User, 14),
        RegisterAlias::LR_USR
    );
}

#[test]
fn register_alias_banked_irq() {
    assert_eq!(
        get_banked_register_alias(Aarch32Mode::Irq, 13),
        RegisterAlias::SP_IRQ
    );
    assert_eq!(
        get_banked_register_alias(Aarch32Mode::Irq, 14),
        RegisterAlias::LR_IRQ
    );
}

#[test]
fn register_alias_banked_svc() {
    assert_eq!(
        get_banked_register_alias(Aarch32Mode::Supervisor, 13),
        RegisterAlias::SP_SVC
    );
    assert_eq!(
        get_banked_register_alias(Aarch32Mode::Supervisor, 14),
        RegisterAlias::LR_SVC
    );
}

#[test]
fn register_alias_banked_abt() {
    assert_eq!(
        get_banked_register_alias(Aarch32Mode::Abort, 13),
        RegisterAlias::SP_ABT
    );
    assert_eq!(
        get_banked_register_alias(Aarch32Mode::Abort, 14),
        RegisterAlias::LR_ABT
    );
}

#[test]
fn register_alias_banked_und() {
    assert_eq!(
        get_banked_register_alias(Aarch32Mode::Undefined, 13),
        RegisterAlias::SP_UND
    );
    assert_eq!(
        get_banked_register_alias(Aarch32Mode::Undefined, 14),
        RegisterAlias::LR_UND
    );
}

#[test]
fn register_alias_banked_hyp() {
    assert_eq!(
        get_banked_register_alias(Aarch32Mode::Hypervisor, 13),
        RegisterAlias::SP_HYP
    );
    assert_eq!(
        get_banked_register_alias(Aarch32Mode::Hypervisor, 14),
        RegisterAlias::LR_USR
    );
}

// ===================================================================
// ALU helper tests
// ===================================================================

fn make_a32_alu_ctx(set_flags: bool) -> ArmEmitterContext {
    let mut ctx = ArmEmitterContext::new(0x1000, true, false, Aarch32Mode::User, false);
    // ADDS R0, R1, #1: cond=AL, I=1, S=set_flags, op=ADD(0100), Rn=1, Rd=0, imm=1
    let s_bit: u32 = if set_flags { 1 << 20 } else { 0 };
    let raw = 0xE280_0001 | s_bit | (1 << 16); // Rn=1 in bits[19:16]
    let op = OpCode32AluImm::create(InstName::Add, 0x1000, raw);
    ctx.curr_op = Some(CurrOp::A32(op));
    ctx
}

fn make_a32_alu_ctx_in_it_block() -> ArmEmitterContext {
    let mut ctx = ArmEmitterContext::new(0x1000, true, false, Aarch32Mode::User, false);
    // No S bit.
    let raw = 0xE280_0001 | (1 << 16); // ADD R0, R1, #1 (no S)
    let op = OpCode32AluImm::create(InstName::Add, 0x1000, raw);
    ctx.curr_op = Some(CurrOp::A32(op));
    // Put it inside an IT block.
    ctx.set_if_then_block_state(vec![Condition::Eq, Condition::Eq]);
    ctx
}

// -- should_set_flags --

#[test]
fn should_set_flags_a64_always_true() {
    let ctx = make_a64_ctx();
    assert!(should_set_flags(&ctx));
}

#[test]
fn should_set_flags_a32_with_s_bit() {
    let ctx = make_a32_alu_ctx(true);
    assert!(should_set_flags(&ctx));
}

#[test]
fn should_set_flags_a32_without_s_bit() {
    let ctx = make_a32_alu_ctx(false);
    assert!(!should_set_flags(&ctx));
}

#[test]
fn should_set_flags_a32_in_it_block_no_s() {
    // Inside IT block with no S bit -> false (because set_flags=false wins).
    let ctx = make_a32_alu_ctx_in_it_block();
    assert!(!should_set_flags(&ctx));
}

// -- emit_nz_flags_check --

#[test]
fn emit_nz_flags_check_generates_operations() {
    let mut ctx = make_a64_ctx();
    let val = ctx.ctx.const_i64(42);
    let ops_before = ctx.ctx.operation_count();
    emit_nz_flags_check(&mut ctx, val);
    // Should have generated operations for comparing, and two flag sets.
    assert!(ctx.ctx.operation_count() > ops_before);
}

// -- emit_adds_c_check --

#[test]
fn emit_adds_c_check_generates_operations() {
    let mut ctx = make_a64_ctx();
    let n = ctx.ctx.const_i64(100);
    let d = ctx.ctx.const_i64(50);
    let ops_before = ctx.ctx.operation_count();
    emit_adds_c_check(&mut ctx, n, d);
    assert!(ctx.ctx.operation_count() > ops_before);
}

// -- emit_subs_c_check --

#[test]
fn emit_subs_c_check_generates_operations() {
    let mut ctx = make_a64_ctx();
    let n = ctx.ctx.const_i64(100);
    let m = ctx.ctx.const_i64(50);
    let ops_before = ctx.ctx.operation_count();
    emit_subs_c_check(&mut ctx, n, m);
    assert!(ctx.ctx.operation_count() > ops_before);
}

// -- emit_reverse_bits_32 --

#[test]
fn emit_reverse_bits_32_generates_operations() {
    let mut ctx = make_a64_ctx();
    let v = ctx.ctx.const_i32(0x1234);
    let r = emit_reverse_bits_32(&mut ctx, v);
    assert!(!r.is_none());
    // Should create a lot of IR operations for the bit manipulation.
    assert!(ctx.ctx.operation_count() > 10);
}

// -- emit_reverse_bytes_16 --

#[test]
fn emit_reverse_bytes_16_64_generates_operations() {
    let mut ctx = make_a64_ctx();
    let v = ctx.ctx.const_i64(0x1234_5678);
    let r = emit_reverse_bytes_16_64(&mut ctx, v);
    assert!(!r.is_none());
}

#[test]
fn emit_reverse_bytes_16_32_generates_operations() {
    let mut ctx = make_a64_ctx();
    let v = ctx.ctx.const_i32(0x1234);
    let r = emit_reverse_bytes_16_32(&mut ctx, v);
    assert!(!r.is_none());
    // Should include a ConvertI64ToI32 at the end.
    assert!(ctx.ctx.operation_count() > 3);
}

// -- get_alu_n --

#[test]
fn get_alu_n_a64_alu_imm() {
    let mut ctx = make_a64_ctx();
    // ADD X0, X0, #0 -> Rn=0, not logical -> uses SP
    let n = get_alu_n(&mut ctx);
    assert!(!n.is_none());
}

#[test]
fn get_alu_n_a32_alu_imm() {
    let mut ctx = make_a32_alu_ctx(false);
    let n = get_alu_n(&mut ctx);
    assert!(!n.is_none());
}

#[test]
fn get_alu_n_reads_zr_not_sp_for_ccmp() {
    use crate::intermediate_repr::OperandKind;
    // Regression: C# `GetAluN` returns `GetIntOrZR` for CCMP/CCMN (DataOp==Logical /
    // IOpCodeAluRs), so `CCMP X31, ...` compares the ZERO register, not the stack
    // pointer. The CCMP arms previously read SP, producing wrong NZCV when Rn==31.
    // Encoding 0xFA45_0BE0 = the `make_a64_ccmp_imm_ctx` CCMP (0xFA45_0820) with the
    // Rn field (bits 9-5) set to 31; DataOp is Logical (bits 24-25 == 2).
    let mut ctx = ArmEmitterContext::new(0x1000, true, false, Aarch32Mode::User, false);
    let op = OpCodeCcmpImm::create(InstName::Ccmp, 0x1000, 0xFA45_0BE0);
    ctx.curr_op = Some(CurrOp::A64(op));
    let n = get_alu_n(&mut ctx);
    let operand = ctx.ctx.operand(n);
    // The zero register is a constant 0, NOT a register read of x31 (SP).
    assert_eq!(
        operand.kind,
        OperandKind::Constant,
        "CCMP Rn=31 must read XZR (const 0), not the stack pointer",
    );
    assert_eq!(operand.value, 0, "XZR is zero");
}

// -- get_alu_m --

#[test]
fn get_alu_m_a64_imm_64bit() {
    let mut ctx = make_a64_ctx();
    let m = get_alu_m(&mut ctx, false);
    // Should be const_i64(0) since immediate is 0.
    let op = ctx.ctx.operand(m);
    assert_eq!(op.ty, OperandType::I64);
}

#[test]
fn get_alu_m_a64_imm_32bit() {
    let mut ctx = make_a64_ctx_32();
    let m = get_alu_m(&mut ctx, false);
    let op = ctx.ctx.operand(m);
    assert_eq!(op.ty, OperandType::I32);
}

#[test]
fn get_alu_m_a32_imm() {
    let mut ctx = make_a32_alu_ctx(false);
    let m = get_alu_m(&mut ctx, false);
    let op = ctx.ctx.operand(m);
    // A32 immediate -> const_i32.
    assert_eq!(op.ty, OperandType::I32);
}

// -- decode_imm_shift --

#[test]
fn decode_imm_shift_lsl_zero_stays_zero() {
    assert_eq!(decode_imm_shift(ShiftType::Lsl, 0), 0);
}

#[test]
fn decode_imm_shift_lsr_zero_becomes_32() {
    assert_eq!(decode_imm_shift(ShiftType::Lsr, 0), 32);
}

#[test]
fn decode_imm_shift_asr_zero_becomes_32() {
    assert_eq!(decode_imm_shift(ShiftType::Asr, 0), 32);
}

#[test]
fn decode_imm_shift_ror_zero_becomes_1() {
    assert_eq!(decode_imm_shift(ShiftType::Ror, 0), 1);
}

#[test]
fn decode_imm_shift_nonzero_passthrough() {
    assert_eq!(decode_imm_shift(ShiftType::Lsl, 5), 5);
    assert_eq!(decode_imm_shift(ShiftType::Lsr, 12), 12);
    assert_eq!(decode_imm_shift(ShiftType::Asr, 31), 31);
    assert_eq!(decode_imm_shift(ShiftType::Ror, 7), 7);
}

// -- emit_if_helper --

#[test]
fn emit_if_helper_true_branch() {
    let mut ctx = make_a64_ctx();
    let cond = ctx.ctx.const_i32(1);
    let ops_before = ctx.ctx.operation_count();
    emit_if_helper(&mut ctx, cond, true, |ctx| {
        let _x = ctx.ctx.const_i32(42);
    });
    // Should emit: branch_if_false, const, mark_label
    assert!(ctx.ctx.operation_count() > ops_before);
}

#[test]
fn emit_if_helper_false_branch() {
    let mut ctx = make_a64_ctx();
    let cond = ctx.ctx.const_i32(0);
    let ops_before = ctx.ctx.operation_count();
    emit_if_helper(&mut ctx, cond, false, |ctx| {
        let _x = ctx.ctx.const_i32(99);
    });
    assert!(ctx.ctx.operation_count() > ops_before);
}

// ---------------------------------------------------------------------------
// A64 ALU shifted-register context helpers
// ---------------------------------------------------------------------------

/// Create a context with `ADD X0, X0, X1` (64-bit shifted register).
fn make_a64_alu_rs_ctx() -> ArmEmitterContext {
    let mut ctx = ArmEmitterContext::new(0x1000, true, false, Aarch32Mode::User, false);
    use crate::decoders::OpCodeAluRs;
    // ADD X0, X0, X1, LSL #0  =>  0x8B010000
    let op = OpCodeAluRs::create(InstName::Add, 0x1000, 0x8B01_0000);
    ctx.curr_op = Some(CurrOp::A64(op));
    ctx
}

/// Create a context with `ADD W0, W0, W1` (32-bit shifted register).
fn make_a64_alu_rs_ctx_32() -> ArmEmitterContext {
    let mut ctx = ArmEmitterContext::new(0x1000, true, false, Aarch32Mode::User, false);
    use crate::decoders::OpCodeAluRs;
    // ADD W0, W0, W1, LSL #0  =>  0x0B010000
    let op = OpCodeAluRs::create(InstName::Add, 0x1000, 0x0B01_0000);
    ctx.curr_op = Some(CurrOp::A64(op));
    ctx
}

/// Create a context with `CLZ X0, X0` (unary ALU).
fn make_a64_alu_ctx() -> ArmEmitterContext {
    let mut ctx = ArmEmitterContext::new(0x1000, true, false, Aarch32Mode::User, false);
    use crate::decoders::OpCodeAlu;
    // CLZ X0, X0  =>  0xDAC01000
    let op = OpCodeAlu::create(InstName::Clz, 0x1000, 0xDAC0_1000);
    ctx.curr_op = Some(CurrOp::A64(op));
    ctx
}

/// Create a context with `EXTR X0, X0, X1, #4` (shifted register, Rm != Rn).
fn make_a64_extr_ctx() -> ArmEmitterContext {
    let mut ctx = ArmEmitterContext::new(0x1000, true, false, Aarch32Mode::User, false);
    use crate::decoders::OpCodeAluRs;
    // EXTR X0, X0, X1, #4  =>  0x93C11000
    // sf=1, op21=00, N=1, Rm=X1(00001), imms=000100, Rn=X0(00000), Rd=X0(00000)
    let op = OpCodeAluRs::create(InstName::Extr, 0x1000, 0x93C1_1000);
    ctx.curr_op = Some(CurrOp::A64(op));
    ctx
}

// ---------------------------------------------------------------------------
// A64 ALU emitter tests -- emit_adc / emit_adcs
// ---------------------------------------------------------------------------

#[test]
fn emit_adc_generates_ops() {
    let mut ctx = make_a64_alu_rs_ctx();
    let ops_before = ctx.ctx.operation_count();
    emit_adc(&mut ctx);
    assert!(
        ctx.ctx.operation_count() > ops_before,
        "ADC should emit operations"
    );
}

#[test]
fn emit_adcs_generates_ops() {
    let mut ctx = make_a64_alu_rs_ctx();
    let ops_before = ctx.ctx.operation_count();
    emit_adcs(&mut ctx);
    assert!(
        ctx.ctx.operation_count() > ops_before,
        "ADCS should emit operations"
    );
}

#[test]
fn emit_adcs_more_than_adc() {
    let mut ctx1 = make_a64_alu_rs_ctx();
    let b1 = ctx1.ctx.operation_count();
    emit_adc(&mut ctx1);
    let adc_ops = ctx1.ctx.operation_count() - b1;

    let mut ctx2 = make_a64_alu_rs_ctx();
    let b2 = ctx2.ctx.operation_count();
    emit_adcs(&mut ctx2);
    let adcs_ops = ctx2.ctx.operation_count() - b2;

    assert!(
        adcs_ops > adc_ops,
        "ADCS should emit more ops than ADC (flag checks)"
    );
}

// ---------------------------------------------------------------------------
// A64 ALU emitter tests -- emit_add / emit_adds
// ---------------------------------------------------------------------------

#[test]
fn emit_add_generates_ops() {
    let mut ctx = make_a64_alu_rs_ctx();
    let ops_before = ctx.ctx.operation_count();
    emit_add(&mut ctx);
    assert!(ctx.ctx.operation_count() > ops_before);
}

#[test]
fn emit_adds_generates_ops() {
    let mut ctx = make_a64_alu_rs_ctx();
    let ops_before = ctx.ctx.operation_count();
    emit_adds(&mut ctx);
    assert!(ctx.ctx.operation_count() > ops_before);
}

#[test]
fn emit_adds_more_than_add() {
    let mut ctx1 = make_a64_alu_rs_ctx();
    let b1 = ctx1.ctx.operation_count();
    emit_add(&mut ctx1);
    let add_ops = ctx1.ctx.operation_count() - b1;

    let mut ctx2 = make_a64_alu_rs_ctx();
    let b2 = ctx2.ctx.operation_count();
    emit_adds(&mut ctx2);
    let adds_ops = ctx2.ctx.operation_count() - b2;

    assert!(
        adds_ops > add_ops,
        "ADDS should emit more ops than ADD (flag checks)"
    );
}

// ---------------------------------------------------------------------------
// A64 ALU emitter tests -- emit_and / emit_ands
// ---------------------------------------------------------------------------

#[test]
fn emit_and_generates_ops() {
    let mut ctx = make_a64_alu_rs_ctx();
    let ops_before = ctx.ctx.operation_count();
    emit_and(&mut ctx);
    assert!(ctx.ctx.operation_count() > ops_before);
}

#[test]
fn emit_ands_generates_ops() {
    let mut ctx = make_a64_alu_rs_ctx();
    let ops_before = ctx.ctx.operation_count();
    emit_ands(&mut ctx);
    assert!(ctx.ctx.operation_count() > ops_before);
}

// ---------------------------------------------------------------------------
// A64 ALU emitter tests -- shift/rotate
// ---------------------------------------------------------------------------

#[test]
fn emit_asrv_generates_ops() {
    let mut ctx = make_a64_alu_rs_ctx();
    let ops_before = ctx.ctx.operation_count();
    emit_asrv(&mut ctx);
    assert!(ctx.ctx.operation_count() > ops_before);
}

#[test]
fn emit_lslv_generates_ops() {
    let mut ctx = make_a64_alu_rs_ctx();
    let ops_before = ctx.ctx.operation_count();
    emit_lslv(&mut ctx);
    assert!(ctx.ctx.operation_count() > ops_before);
}

#[test]
fn emit_lsrv_generates_ops() {
    let mut ctx = make_a64_alu_rs_ctx();
    let ops_before = ctx.ctx.operation_count();
    emit_lsrv(&mut ctx);
    assert!(ctx.ctx.operation_count() > ops_before);
}

#[test]
fn emit_rorv_generates_ops() {
    let mut ctx = make_a64_alu_rs_ctx();
    let ops_before = ctx.ctx.operation_count();
    emit_rorv(&mut ctx);
    assert!(ctx.ctx.operation_count() > ops_before);
}

// ---------------------------------------------------------------------------
// A64 ALU emitter tests -- BIC / BICS
// ---------------------------------------------------------------------------

#[test]
fn emit_bic_generates_ops() {
    let mut ctx = make_a64_alu_rs_ctx();
    let ops_before = ctx.ctx.operation_count();
    emit_bic(&mut ctx);
    assert!(ctx.ctx.operation_count() > ops_before);
}

#[test]
fn emit_bics_generates_ops() {
    let mut ctx = make_a64_alu_rs_ctx();
    let ops_before = ctx.ctx.operation_count();
    emit_bics(&mut ctx);
    assert!(ctx.ctx.operation_count() > ops_before);
}

// ---------------------------------------------------------------------------
// A64 ALU emitter tests -- CLS / CLZ
// ---------------------------------------------------------------------------

#[test]
fn emit_cls_generates_ops() {
    let mut ctx = make_a64_alu_ctx();
    let ops_before = ctx.ctx.operation_count();
    emit_cls(&mut ctx);
    assert!(ctx.ctx.operation_count() > ops_before);
}

#[test]
fn emit_clz_generates_ops() {
    let mut ctx = make_a64_alu_ctx();
    let ops_before = ctx.ctx.operation_count();
    emit_clz(&mut ctx);
    assert!(ctx.ctx.operation_count() > ops_before);
}

// ---------------------------------------------------------------------------
// A64 ALU emitter tests -- logic
// ---------------------------------------------------------------------------

#[test]
fn emit_eon_generates_ops() {
    let mut ctx = make_a64_alu_rs_ctx();
    let ops_before = ctx.ctx.operation_count();
    emit_eon(&mut ctx);
    assert!(ctx.ctx.operation_count() > ops_before);
}

#[test]
fn emit_eor_generates_ops() {
    let mut ctx = make_a64_alu_rs_ctx();
    let ops_before = ctx.ctx.operation_count();
    emit_eor(&mut ctx);
    assert!(ctx.ctx.operation_count() > ops_before);
}

#[test]
fn emit_orn_generates_ops() {
    let mut ctx = make_a64_alu_rs_ctx();
    let ops_before = ctx.ctx.operation_count();
    emit_orn(&mut ctx);
    assert!(ctx.ctx.operation_count() > ops_before);
}

#[test]
fn emit_orr_generates_ops() {
    let mut ctx = make_a64_alu_rs_ctx();
    let ops_before = ctx.ctx.operation_count();
    emit_orr(&mut ctx);
    assert!(ctx.ctx.operation_count() > ops_before);
}

// ---------------------------------------------------------------------------
// A64 ALU emitter tests -- EXTR
// ---------------------------------------------------------------------------

#[test]
fn emit_extr_generates_ops() {
    let mut ctx = make_a64_extr_ctx();
    let ops_before = ctx.ctx.operation_count();
    emit_extr(&mut ctx);
    assert!(ctx.ctx.operation_count() > ops_before);
}

// ---------------------------------------------------------------------------
// A64 ALU emitter tests -- SBC / SBCS
// ---------------------------------------------------------------------------

#[test]
fn emit_sbc_generates_ops() {
    let mut ctx = make_a64_alu_rs_ctx();
    let ops_before = ctx.ctx.operation_count();
    emit_sbc(&mut ctx);
    assert!(ctx.ctx.operation_count() > ops_before);
}

#[test]
fn emit_sbcs_generates_ops() {
    let mut ctx = make_a64_alu_rs_ctx();
    let ops_before = ctx.ctx.operation_count();
    emit_sbcs(&mut ctx);
    assert!(ctx.ctx.operation_count() > ops_before);
}

// ---------------------------------------------------------------------------
// A64 ALU emitter tests -- SUB / SUBS
// ---------------------------------------------------------------------------

#[test]
fn emit_sub_generates_ops() {
    let mut ctx = make_a64_alu_rs_ctx();
    let ops_before = ctx.ctx.operation_count();
    emit_sub(&mut ctx);
    assert!(ctx.ctx.operation_count() > ops_before);
}

#[test]
fn emit_subs_generates_ops() {
    let mut ctx = make_a64_alu_rs_ctx();
    let ops_before = ctx.ctx.operation_count();
    emit_subs(&mut ctx);
    assert!(ctx.ctx.operation_count() > ops_before);
}

// ---------------------------------------------------------------------------
// A64 ALU emitter tests -- RBIT / REV
// ---------------------------------------------------------------------------

#[test]
fn emit_rbit_generates_ops() {
    let mut ctx = make_a64_alu_ctx();
    let ops_before = ctx.ctx.operation_count();
    emit_rbit(&mut ctx);
    assert!(ctx.ctx.operation_count() > ops_before);
}

#[test]
fn emit_rev16_generates_ops() {
    let mut ctx = make_a64_alu_ctx();
    let ops_before = ctx.ctx.operation_count();
    emit_rev16(&mut ctx);
    assert!(ctx.ctx.operation_count() > ops_before);
}

#[test]
fn emit_rev32_generates_ops() {
    let mut ctx = make_a64_alu_ctx();
    let ops_before = ctx.ctx.operation_count();
    emit_rev32(&mut ctx);
    assert!(ctx.ctx.operation_count() > ops_before);
}

#[test]
fn emit_rev64_generates_ops() {
    let mut ctx = make_a64_alu_ctx();
    let ops_before = ctx.ctx.operation_count();
    emit_rev64(&mut ctx);
    assert!(ctx.ctx.operation_count() > ops_before);
}

// ---------------------------------------------------------------------------
// A64 ALU emitter tests -- 32-bit mode
// ---------------------------------------------------------------------------

#[test]
fn emit_add_32bit_generates_ops() {
    let mut ctx = make_a64_alu_rs_ctx_32();
    let ops_before = ctx.ctx.operation_count();
    emit_add(&mut ctx);
    assert!(ctx.ctx.operation_count() > ops_before);
}

#[test]
fn emit_sub_32bit_generates_ops() {
    let mut ctx = make_a64_alu_rs_ctx_32();
    let ops_before = ctx.ctx.operation_count();
    emit_sub(&mut ctx);
    assert!(ctx.ctx.operation_count() > ops_before);
}

// ---------------------------------------------------------------------------
// A64 ALU emitter tests -- set_alu_d variants
// ---------------------------------------------------------------------------

#[test]
fn set_alu_d_stores_to_register() {
    let mut ctx = make_a64_alu_rs_ctx();
    let val = ctx.ctx.const_i64(42);
    let ops_before = ctx.ctx.operation_count();
    set_alu_d(&mut ctx, val);
    assert!(ctx.ctx.operation_count() > ops_before);
}

#[test]
fn set_alu_d_or_zr_stores_to_register() {
    let mut ctx = make_a64_alu_rs_ctx();
    let val = ctx.ctx.const_i64(42);
    let ops_before = ctx.ctx.operation_count();
    set_alu_d_or_zr(&mut ctx, val);
    assert!(ctx.ctx.operation_count() > ops_before);
}

// ---------------------------------------------------------------------------
// Flow helper tests -- get_cond_true
// ---------------------------------------------------------------------------

#[test]
fn get_cond_true_al_returns_one() {
    let mut ctx = make_a64_ctx();
    let result = get_cond_true(&mut ctx, Condition::Al);
    let op = ctx.ctx.operand(result);
    assert_eq!(op.ty, OperandType::I32);
}

#[test]
fn get_cond_true_nv_returns_one() {
    let mut ctx = make_a64_ctx();
    let result = get_cond_true(&mut ctx, Condition::Nv);
    let op = ctx.ctx.operand(result);
    assert_eq!(op.ty, OperandType::I32);
}

#[test]
fn get_cond_true_eq_generates_flag_read() {
    let mut ctx = make_a64_ctx();
    let result = get_cond_true(&mut ctx, Condition::Eq);
    let op = ctx.ctx.operand(result);
    assert_eq!(op.ty, OperandType::I32);
}

#[test]
fn get_cond_true_ne_generates_ops() {
    let mut ctx = make_a64_ctx();
    let ops_before = ctx.ctx.operation_count();
    let _result = get_cond_true(&mut ctx, Condition::Ne);
    assert!(ctx.ctx.operation_count() > ops_before);
}

#[test]
fn get_cond_true_all_conditions_produce_i32() {
    let all_conds = [
        Condition::Eq,
        Condition::Ne,
        Condition::GeUn,
        Condition::LtUn,
        Condition::Mi,
        Condition::Pl,
        Condition::Vs,
        Condition::Vc,
        Condition::GtUn,
        Condition::LeUn,
        Condition::Ge,
        Condition::Lt,
        Condition::Gt,
        Condition::Le,
    ];
    for cond in all_conds {
        let mut ctx = make_a64_ctx();
        let result = get_cond_true(&mut ctx, cond);
        let op = ctx.ctx.operand(result);
        assert_eq!(
            op.ty,
            OperandType::I32,
            "Condition {cond:?} result should be I32"
        );
    }
}

// ---------------------------------------------------------------------------
// Flow helper tests -- emit_cond_branch
// ---------------------------------------------------------------------------

#[test]
fn emit_cond_branch_al_does_not_panic() {
    let mut ctx = make_a64_ctx();
    let target = ctx.ctx.label();
    emit_cond_branch(&mut ctx, target, Condition::Al);
}

#[test]
fn emit_cond_branch_conditional_generates_ops() {
    let mut ctx = make_a64_ctx();
    let target = ctx.ctx.label();
    let ops_before = ctx.ctx.operation_count();
    emit_cond_branch(&mut ctx, target, Condition::Eq);
    assert!(ctx.ctx.operation_count() > ops_before);
}

#[test]
fn emit_cond_branch_conditional_more_than_al() {
    let mut ctx1 = make_a64_ctx();
    let t1 = ctx1.ctx.label();
    let b1 = ctx1.ctx.operation_count();
    emit_cond_branch(&mut ctx1, t1, Condition::Al);
    let al_ops = ctx1.ctx.operation_count() - b1;

    let mut ctx2 = make_a64_ctx();
    let t2 = ctx2.ctx.label();
    let b2 = ctx2.ctx.operation_count();
    emit_cond_branch(&mut ctx2, t2, Condition::Eq);
    let eq_ops = ctx2.ctx.operation_count() - b2;

    assert!(
        eq_ops > al_ops,
        "Conditional branch should emit more ops than AL"
    );
}

// ---------------------------------------------------------------------------
// Flow helper tests -- emit_call
// ---------------------------------------------------------------------------

#[test]
fn emit_call_single_step_generates_return() {
    let mut ctx = ArmEmitterContext::new(0x1000, true, false, Aarch32Mode::User, true);
    use crate::decoders::OpCodeAluImm;
    let op = OpCodeAluImm::create(InstName::Add, 0x1000, 0x9100_0000);
    ctx.curr_op = Some(CurrOp::A64(op));

    let ops_before = ctx.ctx.operation_count();
    emit_call(&mut ctx, 0x2000);
    assert!(ctx.ctx.operation_count() > ops_before);
}

#[test]
fn emit_call_recursive_does_not_panic() {
    let mut ctx = make_a64_ctx();
    emit_call(&mut ctx, 0x1000);
}

#[test]
fn emit_call_non_recursive_generates_dispatch() {
    let mut ctx = make_a64_ctx();
    let ops_before = ctx.ctx.operation_count();
    emit_call(&mut ctx, 0x2000);
    assert!(ctx.ctx.operation_count() > ops_before);
}

// ---------------------------------------------------------------------------
// Flow helper tests -- emit_virtual_call / emit_virtual_jump / emit_return
// ---------------------------------------------------------------------------

#[test]
fn emit_virtual_call_single_step_generates_return() {
    let mut ctx = ArmEmitterContext::new(0x1000, true, false, Aarch32Mode::User, true);
    use crate::decoders::OpCodeAluImm;
    let op = OpCodeAluImm::create(InstName::Add, 0x1000, 0x9100_0000);
    ctx.curr_op = Some(CurrOp::A64(op));

    let target = ctx.ctx.const_i64(0x2000);
    let ops_before = ctx.ctx.operation_count();
    emit_virtual_call(&mut ctx, target);
    assert!(ctx.ctx.operation_count() > ops_before);
}

#[test]
fn emit_virtual_jump_return_generates_return() {
    let mut ctx = make_a64_ctx();
    let target = ctx.ctx.const_i64(0x2000);
    let ops_before = ctx.ctx.operation_count();
    emit_virtual_jump(&mut ctx, target, true);
    assert!(ctx.ctx.operation_count() > ops_before);
}

#[test]
fn emit_return_generates_ops() {
    let mut ctx = make_a64_ctx();
    let target = ctx.ctx.const_i64(0x2000);
    let ops_before = ctx.ctx.operation_count();
    emit_return(&mut ctx, target);
    assert!(ctx.ctx.operation_count() > ops_before);
}

// ---------------------------------------------------------------------------
// Flow helper tests -- emit_bx_write_pc
// ---------------------------------------------------------------------------

#[test]
fn emit_bx_write_pc_generates_ops() {
    let mut ctx = make_a32_ctx();
    let pc = ctx.ctx.const_i32(0x2001_i32); // odd = Thumb
    let ops_before = ctx.ctx.operation_count();
    emit_bx_write_pc(&mut ctx, pc, 0);
    assert!(ctx.ctx.operation_count() > ops_before);
}

#[test]
fn emit_bx_write_pc_lr_generates_ops() {
    let mut ctx = make_a32_ctx();
    let pc = ctx.ctx.const_i32(0x2000_i32); // even = ARM
    let ops_before = ctx.ctx.operation_count();
    emit_bx_write_pc(&mut ctx, pc, RegisterAlias::AARCH32_LR);
    assert!(ctx.ctx.operation_count() > ops_before);
}

// ---------------------------------------------------------------------------
// Flow helper tests -- emit_call_depth_check_and_increment
// ---------------------------------------------------------------------------

#[test]
fn emit_call_depth_check_disabled_is_noop() {
    let mut ctx = make_a64_ctx();
    let addr = ctx.ctx.const_i64(0x1000);
    let ops_before = ctx.ctx.operation_count();
    emit_call_depth_check_and_increment(&mut ctx, addr, false);
    assert_eq!(ctx.ctx.operation_count(), ops_before);
}

#[test]
fn emit_call_depth_check_enabled_generates_ops() {
    let mut ctx = make_a64_ctx();
    let addr = ctx.ctx.const_i64(0x1000);
    let ops_before = ctx.ctx.operation_count();
    emit_call_depth_check_and_increment(&mut ctx, addr, true);
    assert!(ctx.ctx.operation_count() > ops_before);
}

// ---------------------------------------------------------------------------
// A64 Flow emitter tests (inst_emit_flow)
// ---------------------------------------------------------------------------

/// Create a context with `B #offset` (unconditional branch).
fn make_a64_b_ctx() -> ArmEmitterContext {
    let mut ctx = ArmEmitterContext::new(0x1000, true, false, Aarch32Mode::User, false);
    use crate::decoders::OpCodeBImmAl;
    // B #0x100 => target = 0x1100. Encoding: imm26 = 0x40 -> 0x14000040
    let op = OpCodeBImmAl::create(InstName::B, 0x1000, 0x1400_0040);
    ctx.curr_op = Some(CurrOp::A64(op));
    ctx
}

/// Create a context with `B.EQ #offset` (conditional branch).
fn make_a64_b_cond_ctx() -> ArmEmitterContext {
    let mut ctx = ArmEmitterContext::new(0x1000, true, false, Aarch32Mode::User, false);
    use crate::decoders::OpCodeBImmCond;
    // B.EQ #0x20 => imm19 = 0x8, cond = 0 (EQ). Encoding: 0x54000100
    let op = OpCodeBImmCond::create(InstName::B_Cond, 0x1000, 0x5400_0100);
    ctx.curr_op = Some(CurrOp::A64(op));
    ctx
}

/// Create a context with `BLR X1`.
fn make_a64_blr_ctx() -> ArmEmitterContext {
    let mut ctx = ArmEmitterContext::new(0x1000, true, false, Aarch32Mode::User, false);
    use crate::decoders::OpCodeBReg;
    // BLR X1 => 0xD63F0020 (Rn=X1 at bits [9:5])
    let op = OpCodeBReg::create(InstName::Blr, 0x1000, 0xD63F_0020);
    ctx.curr_op = Some(CurrOp::A64(op));
    ctx
}

/// Create a context with `BR X1`.
fn make_a64_br_ctx() -> ArmEmitterContext {
    let mut ctx = ArmEmitterContext::new(0x1000, true, false, Aarch32Mode::User, false);
    use crate::decoders::OpCodeBReg;
    // BR X1 => 0xD61F0020 (Rn=X1)
    let op = OpCodeBReg::create(InstName::Br, 0x1000, 0xD61F_0020);
    ctx.curr_op = Some(CurrOp::A64(op));
    ctx
}

/// Create a context with `RET X30` (default RET).
fn make_a64_ret_ctx() -> ArmEmitterContext {
    let mut ctx = ArmEmitterContext::new(0x1000, true, false, Aarch32Mode::User, false);
    use crate::decoders::OpCodeBReg;
    // RET => 0xD65F03C0 (Rn=X30=LR)
    let op = OpCodeBReg::create(InstName::Ret, 0x1000, 0xD65F_03C0);
    ctx.curr_op = Some(CurrOp::A64(op));
    ctx
}

/// Create a context with `CBZ X0, #offset`.
fn make_a64_cbz_ctx() -> ArmEmitterContext {
    let mut ctx = ArmEmitterContext::new(0x1000, true, false, Aarch32Mode::User, false);
    use crate::decoders::OpCodeBImmCmp;
    // CBZ X0, #0x20 => 0xB4000100 (sf=1, imm19=0x8, Rt=X0)
    let op = OpCodeBImmCmp::create(InstName::Cbz, 0x1000, 0xB400_0100);
    ctx.curr_op = Some(CurrOp::A64(op));
    ctx
}

/// Create a context with `TBZ X0, #5, #offset`.
fn make_a64_tbz_ctx() -> ArmEmitterContext {
    let mut ctx = ArmEmitterContext::new(0x1000, true, false, Aarch32Mode::User, false);
    use crate::decoders::OpCodeBImmTest;
    // TBZ X0, #5, #0x20 => bit=5, imm14=0x8, Rt=X0
    // b5=0, opc=0, b40=00101, imm14=0x8, Rt=X0 => 0x36028100
    let op = OpCodeBImmTest::create(InstName::Tbz, 0x1000, 0x3602_8100);
    ctx.curr_op = Some(CurrOp::A64(op));
    ctx
}

#[test]
fn emit_b_does_not_panic() {
    let mut ctx = make_a64_b_ctx();
    emit_b(&mut ctx);
}

#[test]
fn emit_b_cond_does_not_panic() {
    let mut ctx = make_a64_b_cond_ctx();
    emit_b_cond(&mut ctx);
}

#[test]
fn emit_bl_generates_ops() {
    let mut ctx = make_a64_b_ctx();
    let ops_before = ctx.ctx.operation_count();
    emit_bl(&mut ctx);
    assert!(ctx.ctx.operation_count() > ops_before);
}

#[test]
fn emit_blr_generates_ops() {
    let mut ctx = make_a64_blr_ctx();
    let ops_before = ctx.ctx.operation_count();
    emit_blr(&mut ctx);
    assert!(ctx.ctx.operation_count() > ops_before);
}

#[test]
fn emit_br_generates_ops() {
    let mut ctx = make_a64_br_ctx();
    let ops_before = ctx.ctx.operation_count();
    emit_br(&mut ctx);
    assert!(ctx.ctx.operation_count() > ops_before);
}

#[test]
fn emit_cbz_does_not_panic() {
    let mut ctx = make_a64_cbz_ctx();
    emit_cbz(&mut ctx);
}

#[test]
fn emit_cbnz_does_not_panic() {
    let mut ctx = make_a64_cbz_ctx();
    emit_cbnz(&mut ctx);
}

#[test]
fn emit_ret_generates_ops() {
    let mut ctx = make_a64_ret_ctx();
    let ops_before = ctx.ctx.operation_count();
    emit_ret(&mut ctx);
    assert!(ctx.ctx.operation_count() > ops_before);
}

#[test]
fn emit_tbz_generates_ops() {
    let mut ctx = make_a64_tbz_ctx();
    let ops_before = ctx.ctx.operation_count();
    emit_tbz(&mut ctx);
    assert!(ctx.ctx.operation_count() > ops_before);
}

#[test]
fn emit_tbnz_generates_ops() {
    let mut ctx = make_a64_tbz_ctx();
    let ops_before = ctx.ctx.operation_count();
    emit_tbnz(&mut ctx);
    assert!(ctx.ctx.operation_count() > ops_before);
}

// =========================================================================
// A32 flow32 test helpers
// =========================================================================

/// B imm: `B #offset` (ARM, cond=AL). Encoding: `0xEA00_0000 | imm24`.
/// Target = (address + 8) + (imm24 sign-extended << 2).
fn make_a32_b_imm_ctx() -> ArmEmitterContext {
    let mut ctx = ArmEmitterContext::new(0x1000, true, false, Aarch32Mode::User, false);
    // B +8 => imm24 = 0 (target = 0x1008)
    let op = OpCode32BImm::create(InstName::B, 0x1000, 0xEA00_0000);
    ctx.curr_op = Some(CurrOp::A32(op));
    ctx
}

/// BL imm: `BL #offset`.  Encoding: `0xEB00_0000 | imm24`.
fn make_a32_bl_imm_ctx() -> ArmEmitterContext {
    let mut ctx = ArmEmitterContext::new(0x1000, true, false, Aarch32Mode::User, false);
    let op = OpCode32BImm::create(InstName::Bl, 0x1000, 0xEB00_0000);
    ctx.curr_op = Some(CurrOp::A32(op));
    ctx
}

/// BLX imm: uses cond=NV (`0xFA00_0000`).
fn make_a32_blx_imm_ctx() -> ArmEmitterContext {
    let mut ctx = ArmEmitterContext::new(0x1000, true, false, Aarch32Mode::User, false);
    let op = OpCode32BImm::create(InstName::Blx, 0x1000, 0xFA00_0000);
    ctx.curr_op = Some(CurrOp::A32(op));
    ctx
}

/// BX Rm: `BX R3`. Encoding: `0xE12F_FF10 | rm`.
fn make_a32_bx_ctx() -> ArmEmitterContext {
    let mut ctx = ArmEmitterContext::new(0x1000, true, false, Aarch32Mode::User, false);
    let op = OpCode32BReg::create(InstName::Bx, 0x1000, 0xE12F_FF13); // rm=3
    ctx.curr_op = Some(CurrOp::A32(op));
    ctx
}

/// BLX Rm: `BLX R2`. Encoding: `0xE12F_FF30 | rm`.
fn make_a32_blxr_ctx() -> ArmEmitterContext {
    let mut ctx = ArmEmitterContext::new(0x1000, true, false, Aarch32Mode::User, false);
    let op = OpCode32BReg::create(InstName::Blx, 0x1000, 0xE12F_FF32); // rm=2
    ctx.curr_op = Some(CurrOp::A32(op));
    ctx
}

/// T16 CBZ: compare and branch on zero.
/// Encoding: `0xB100 | (imm5 << 3) | rn`.  imm is encoded in bits [7:3]+bit9.
fn make_t16_cbz_ctx() -> ArmEmitterContext {
    let mut ctx = ArmEmitterContext::new(0x1000, true, false, Aarch32Mode::User, false);
    // CBZ R1, +4 => rn=1, imm_field small non-zero value
    let op = OpCodeT16BImmCmp::create(InstName::Cbz, 0x1000, 0xB101);
    ctx.curr_op = Some(CurrOp::T16(op));
    ctx
}

/// T16 CBNZ: compare and branch on non-zero.
fn make_t16_cbnz_ctx() -> ArmEmitterContext {
    let mut ctx = ArmEmitterContext::new(0x1000, true, false, Aarch32Mode::User, false);
    let op = OpCodeT16BImmCmp::create(InstName::Cbnz, 0x1000, 0xB901);
    ctx.curr_op = Some(CurrOp::T16(op));
    ctx
}

/// T16 IT: If-Then (EQ, T).  Encoding: `0xBF00 | (cond<<4) | mask`.
/// ITEQ: cond=0 (EQ), mask=0x8 (single, T).
fn make_t16_it_ctx() -> ArmEmitterContext {
    let mut ctx = ArmEmitterContext::new(0x1000, true, false, Aarch32Mode::User, false);
    let op = OpCodeT16IfThen::create(InstName::It, 0x1000, 0xBF08); // cond=0(EQ), mask=8
    ctx.curr_op = Some(CurrOp::T16(op));
    ctx
}

// =========================================================================
// A32 flow32 tests
// =========================================================================

#[test]
fn emit_b_32_generates_branch() {
    let mut ctx = make_a32_b_imm_ctx();
    let blocks_before = ctx.ctx.block_count();
    emit_b_32(&mut ctx);
    // Unconditional branch creates a successor block.
    assert!(ctx.ctx.block_count() > blocks_before);
}

#[test]
fn emit_bl_32_generates_ops() {
    let mut ctx = make_a32_bl_imm_ctx();
    let ops_before = ctx.ctx.operation_count();
    emit_bl_32(&mut ctx);
    assert!(ctx.ctx.operation_count() > ops_before);
}

#[test]
fn emit_blx_32_generates_ops() {
    let mut ctx = make_a32_blx_imm_ctx();
    let ops_before = ctx.ctx.operation_count();
    emit_blx_32(&mut ctx);
    assert!(ctx.ctx.operation_count() > ops_before);
}

#[test]
fn emit_blxr_32_generates_ops() {
    let mut ctx = make_a32_blxr_ctx();
    let ops_before = ctx.ctx.operation_count();
    emit_blxr_32(&mut ctx);
    assert!(ctx.ctx.operation_count() > ops_before);
}

#[test]
fn emit_bx_32_generates_ops() {
    let mut ctx = make_a32_bx_ctx();
    let ops_before = ctx.ctx.operation_count();
    emit_bx_32(&mut ctx);
    assert!(ctx.ctx.operation_count() > ops_before);
}

#[test]
fn emit_cbz_32_generates_branch() {
    let mut ctx = make_t16_cbz_ctx();
    let ops_before = ctx.ctx.operation_count();
    emit_cbz_32(&mut ctx);
    assert!(ctx.ctx.operation_count() > ops_before);
}

#[test]
fn emit_cbnz_32_generates_branch() {
    let mut ctx = make_t16_cbnz_ctx();
    let ops_before = ctx.ctx.operation_count();
    emit_cbnz_32(&mut ctx);
    assert!(ctx.ctx.operation_count() > ops_before);
}

#[test]
fn emit_it_32_sets_block_state() {
    let mut ctx = make_t16_it_ctx();
    assert!(!ctx.is_in_if_then_block());
    emit_it_32(&mut ctx);
    assert!(ctx.is_in_if_then_block());
}

// =========================================================================
// A32 ALU test helpers
// =========================================================================

/// Create ALU-immediate context: `ADD R0, R1, #1` (`S=set_flags`).
/// Encoding: cond=AL(0xE), I=1(bit25), S=bit20, op=0100(ADD), Rn=1, Rd=0, imm=1.
fn make_a32_alu_imm_ctx(set_flags: bool) -> ArmEmitterContext {
    let mut ctx = ArmEmitterContext::new(0x1000, true, false, Aarch32Mode::User, false);
    let s_bit: u32 = if set_flags { 1 << 20 } else { 0 };
    // 0xE2800001 = ADD R0, R0, #1 (I=1, op=0100, Rn=0, Rd=0, imm=1)
    // We want Rn=1 => set bits[19:16]=1
    let raw = 0xE280_0001 | s_bit | (1 << 16);
    let op = OpCode32AluImm::create(InstName::Add, 0x1000, raw);
    ctx.curr_op = Some(CurrOp::A32(op));
    ctx
}

/// Create ALU-register context: `ADD R0, R1, R2`.
/// Encoding: cond=AL, S=0, op=0100(ADD), Rn=1, Rd=0, Rm=2.
fn make_a32_alu_reg_ctx() -> ArmEmitterContext {
    let mut ctx = ArmEmitterContext::new(0x1000, true, false, Aarch32Mode::User, false);
    // 0xE0810002 = ADD R0, R1, R2 (data-proc reg, op=0100, Rn=1, Rd=0, shift=0, Rm=2)
    let raw = 0xE081_0002;
    let op = OpCode32AluRsImm::create(InstName::Add, 0x1000, raw);
    ctx.curr_op = Some(CurrOp::A32(op));
    ctx
}

/// Create a MOVT context: `MOVT R0, #0x1234`.
/// Encoding: `0xE340_0000` | (imm4<<16) | Rd<<12 | imm12.
fn make_a32_movt_ctx() -> ArmEmitterContext {
    let mut ctx = ArmEmitterContext::new(0x1000, true, false, Aarch32Mode::User, false);
    // MOVT R0, #0x1234 => imm4=1, imm12=0x234
    let raw = 0xE340_0000 | (1 << 16) | 0x234;
    let op = OpCode32AluImm16::create(InstName::Movt, 0x1000, raw);
    ctx.curr_op = Some(CurrOp::A32(op));
    ctx
}

/// Create bitfield context: `BFC Rd, #lsb, #width`.
/// Using BFI with Rn=15 for BFC, or BFI with real Rn.
/// Encoding: cond=E, `0x7C0_0010` base | rd<<12 | msb<<16 | lsb<<7 | rn.
fn make_a32_bf_ctx(msb: u32, lsb: u32) -> ArmEmitterContext {
    let mut ctx = ArmEmitterContext::new(0x1000, true, false, Aarch32Mode::User, false);
    // BFC R0 (rd=0, rn=15): clear bits [msb:lsb]
    let raw = 0xE7C0_001F | (msb << 16) | (lsb << 7);
    let op = OpCode32AluBf::create(InstName::Bfc, 0x1000, raw);
    ctx.curr_op = Some(CurrOp::A32(op));
    ctx
}

/// Create BFI context with actual rn.
fn make_a32_bfi_ctx() -> ArmEmitterContext {
    let mut ctx = ArmEmitterContext::new(0x1000, true, false, Aarch32Mode::User, false);
    // BFI R0, R1: rd=0, rn=1, msb=7, lsb=0
    let raw = 0xE7C0_0011 | (7 << 16);
    let op = OpCode32AluBf::create(InstName::Bfi, 0x1000, raw);
    ctx.curr_op = Some(CurrOp::A32(op));
    ctx
}

/// SBFX context: Rd=0, Rn=1, lsb=4, widthm1=7.
fn make_a32_sbfx_ctx() -> ArmEmitterContext {
    let mut ctx = ArmEmitterContext::new(0x1000, true, false, Aarch32Mode::User, false);
    // SBFX: bits [20:16]=widthm1=7, bits[11:7]=lsb=4, bits[3:0]=rn=1
    let raw = 0xE7A0_0251; // rd=0, widthm1(msb)=7<<16, lsb=4<<7, rn=1
    let op = OpCode32AluBf::create(InstName::Sbfx, 0x1000, raw);
    ctx.curr_op = Some(CurrOp::A32(op));
    ctx
}

/// Create ALU-register context for `AluReg` variants (div, packed ops).
/// `ADD R0, R1, R2` using `OpCode32AluReg`.
fn make_a32_alu_reg_simple_ctx() -> ArmEmitterContext {
    let mut ctx = ArmEmitterContext::new(0x1000, true, false, Aarch32Mode::User, false);
    let raw = 0xE081_0002; // ADD R0, R1, R2
    let op = OpCode32AluReg::create(InstName::Add, 0x1000, raw);
    ctx.curr_op = Some(CurrOp::A32(op));
    ctx
}

/// SXTB context: SXTB R0, R2, ROR #0.
/// Using `AluUx`: rd=0, rn=PC(15), rm=2, rotate=0.
fn make_a32_ux_ctx() -> ArmEmitterContext {
    let mut ctx = ArmEmitterContext::new(0x1000, true, false, Aarch32Mode::User, false);
    // SXTB: 0xE6AF_0072 = rd=0, rn=15(PC), rm=2, rotate=0
    // Encoding: cond=E, 06AF0072 where bits[19:16]=Rn=F, bits[15:12]=Rd=0,
    // bits[11:10]=rotate, bits[3:0]=Rm=2
    let raw = 0xE6AF_0072;
    let op = OpCode32AluUx::create(InstName::Sxtb, 0x1000, raw);
    ctx.curr_op = Some(CurrOp::A32(op));
    ctx
}

/// SSAT context: `SSAT R0, #16, R1, LSL #0`.
fn make_a32_ssat_ctx() -> ArmEmitterContext {
    let mut ctx = ArmEmitterContext::new(0x1000, true, false, Aarch32Mode::User, false);
    // SSAT: sat_imm=15 (bits[20:16]=15 => saturate to 16), rd=0, rn=1, imm5=0, shift=LSL
    let raw = 0xE6AF_0011; // approximate encoding
    let op = OpCode32Sat::create(InstName::Ssat, 0x1000, raw);
    ctx.curr_op = Some(CurrOp::A32(op));
    ctx
}

/// SSAT16 context.
fn make_a32_ssat16_ctx() -> ArmEmitterContext {
    let mut ctx = ArmEmitterContext::new(0x1000, true, false, Aarch32Mode::User, false);
    // Encoding: sat_imm=bits[19:16]=7, rd=bits[15:12]=0, rn=bits[3:0]=1
    let raw = 0xE6A0_0F31; // sat_imm=0 (bits[19:16]), rd=0, rn=1
    let op = OpCode32Sat16::create(InstName::Ssat16, 0x1000, raw);
    ctx.curr_op = Some(CurrOp::A32(op));
    ctx
}

// =========================================================================
// A32 ALU basic operation tests
// =========================================================================

#[test]
fn emit_add_32_generates_ops() {
    let mut ctx = make_a32_alu_imm_ctx(false);
    let ops_before = ctx.ctx.operation_count();
    emit_add_32(&mut ctx);
    assert!(ctx.ctx.operation_count() > ops_before);
}

#[test]
fn emit_add_32_with_flags_generates_more_ops() {
    let mut ctx_no_flags = make_a32_alu_imm_ctx(false);
    emit_add_32(&mut ctx_no_flags);
    let count_no_flags = ctx_no_flags.ctx.operation_count();

    let mut ctx_flags = make_a32_alu_imm_ctx(true);
    emit_add_32(&mut ctx_flags);
    let count_flags = ctx_flags.ctx.operation_count();

    // With flags set, more operations should be emitted (N, Z, C, V checks).
    assert!(count_flags > count_no_flags);
}

#[test]
fn emit_adc_32_generates_ops() {
    let mut ctx = make_a32_alu_imm_ctx(false);
    ctx.curr_op = Some(CurrOp::A32(OpCode32AluImm::create(
        InstName::Adc,
        0x1000,
        0xE2A1_0001,
    )));
    let ops_before = ctx.ctx.operation_count();
    emit_adc_32(&mut ctx);
    assert!(ctx.ctx.operation_count() > ops_before);
}

#[test]
fn emit_sub_32_generates_ops() {
    let mut ctx = make_a32_alu_imm_ctx(false);
    ctx.curr_op = Some(CurrOp::A32(OpCode32AluImm::create(
        InstName::Sub,
        0x1000,
        0xE241_0001,
    )));
    let ops_before = ctx.ctx.operation_count();
    emit_sub_32(&mut ctx);
    assert!(ctx.ctx.operation_count() > ops_before);
}

#[test]
fn emit_rsb_32_generates_ops() {
    let mut ctx = make_a32_alu_imm_ctx(false);
    ctx.curr_op = Some(CurrOp::A32(OpCode32AluImm::create(
        InstName::Rsb,
        0x1000,
        0xE261_0001,
    )));
    let ops_before = ctx.ctx.operation_count();
    emit_rsb_32(&mut ctx);
    assert!(ctx.ctx.operation_count() > ops_before);
}

#[test]
fn emit_and_32_generates_ops() {
    let mut ctx = make_a32_alu_imm_ctx(false);
    ctx.curr_op = Some(CurrOp::A32(OpCode32AluImm::create(
        InstName::And,
        0x1000,
        0xE201_0001,
    )));
    let ops_before = ctx.ctx.operation_count();
    emit_and_32(&mut ctx);
    assert!(ctx.ctx.operation_count() > ops_before);
}

#[test]
fn emit_orr_32_generates_ops() {
    let mut ctx = make_a32_alu_imm_ctx(false);
    ctx.curr_op = Some(CurrOp::A32(OpCode32AluImm::create(
        InstName::Orr,
        0x1000,
        0xE381_0001,
    )));
    let ops_before = ctx.ctx.operation_count();
    emit_orr_32(&mut ctx);
    assert!(ctx.ctx.operation_count() > ops_before);
}

#[test]
fn emit_eor_32_generates_ops() {
    let mut ctx = make_a32_alu_imm_ctx(false);
    ctx.curr_op = Some(CurrOp::A32(OpCode32AluImm::create(
        InstName::Eor,
        0x1000,
        0xE221_0001,
    )));
    let ops_before = ctx.ctx.operation_count();
    emit_eor_32(&mut ctx);
    assert!(ctx.ctx.operation_count() > ops_before);
}

#[test]
fn emit_bic_32_generates_ops() {
    let mut ctx = make_a32_alu_imm_ctx(false);
    ctx.curr_op = Some(CurrOp::A32(OpCode32AluImm::create(
        InstName::Bic,
        0x1000,
        0xE3C1_0001,
    )));
    let ops_before = ctx.ctx.operation_count();
    emit_bic_32(&mut ctx);
    assert!(ctx.ctx.operation_count() > ops_before);
}

#[test]
fn emit_mov_32_generates_ops() {
    let mut ctx = make_a32_alu_imm_ctx(false);
    ctx.curr_op = Some(CurrOp::A32(OpCode32AluImm::create(
        InstName::Mov,
        0x1000,
        0xE3A0_0001,
    )));
    let ops_before = ctx.ctx.operation_count();
    emit_mov_32(&mut ctx);
    assert!(ctx.ctx.operation_count() > ops_before);
}

#[test]
fn emit_mvn_32_generates_ops() {
    let mut ctx = make_a32_alu_imm_ctx(false);
    ctx.curr_op = Some(CurrOp::A32(OpCode32AluImm::create(
        InstName::Mvn,
        0x1000,
        0xE3E0_0001,
    )));
    let ops_before = ctx.ctx.operation_count();
    emit_mvn_32(&mut ctx);
    assert!(ctx.ctx.operation_count() > ops_before);
}

#[test]
fn emit_orn_32_generates_ops() {
    let mut ctx = make_a32_alu_imm_ctx(false);
    ctx.curr_op = Some(CurrOp::A32(OpCode32AluImm::create(
        InstName::Orn,
        0x1000,
        0xE381_0001,
    )));
    let ops_before = ctx.ctx.operation_count();
    emit_orn_32(&mut ctx);
    assert!(ctx.ctx.operation_count() > ops_before);
}

#[test]
fn emit_sbc_32_generates_ops() {
    let mut ctx = make_a32_alu_imm_ctx(false);
    ctx.curr_op = Some(CurrOp::A32(OpCode32AluImm::create(
        InstName::Sbc,
        0x1000,
        0xE2C1_0001,
    )));
    let ops_before = ctx.ctx.operation_count();
    emit_sbc_32(&mut ctx);
    assert!(ctx.ctx.operation_count() > ops_before);
}

#[test]
fn emit_rsc_32_generates_ops() {
    let mut ctx = make_a32_alu_imm_ctx(false);
    ctx.curr_op = Some(CurrOp::A32(OpCode32AluImm::create(
        InstName::Rsc,
        0x1000,
        0xE2E1_0001,
    )));
    let ops_before = ctx.ctx.operation_count();
    emit_rsc_32(&mut ctx);
    assert!(ctx.ctx.operation_count() > ops_before);
}

// -- Compare operations --

#[test]
fn emit_cmp_32_generates_ops() {
    let mut ctx = make_a32_alu_imm_ctx(true);
    ctx.curr_op = Some(CurrOp::A32(OpCode32AluImm::create(
        InstName::Cmp,
        0x1000,
        0xE351_0001,
    )));
    let ops_before = ctx.ctx.operation_count();
    emit_cmp_32(&mut ctx);
    assert!(ctx.ctx.operation_count() > ops_before);
}

#[test]
fn emit_cmn_32_generates_ops() {
    let mut ctx = make_a32_alu_imm_ctx(true);
    ctx.curr_op = Some(CurrOp::A32(OpCode32AluImm::create(
        InstName::Cmn,
        0x1000,
        0xE371_0001,
    )));
    let ops_before = ctx.ctx.operation_count();
    emit_cmn_32(&mut ctx);
    assert!(ctx.ctx.operation_count() > ops_before);
}

#[test]
fn emit_tst_32_generates_ops() {
    let mut ctx = make_a32_alu_imm_ctx(true);
    ctx.curr_op = Some(CurrOp::A32(OpCode32AluImm::create(
        InstName::Tst,
        0x1000,
        0xE311_0001,
    )));
    let ops_before = ctx.ctx.operation_count();
    emit_tst_32(&mut ctx);
    assert!(ctx.ctx.operation_count() > ops_before);
}

#[test]
fn emit_teq_32_generates_ops() {
    let mut ctx = make_a32_alu_imm_ctx(true);
    ctx.curr_op = Some(CurrOp::A32(OpCode32AluImm::create(
        InstName::Teq,
        0x1000,
        0xE331_0001,
    )));
    let ops_before = ctx.ctx.operation_count();
    emit_teq_32(&mut ctx);
    assert!(ctx.ctx.operation_count() > ops_before);
}

// -- MUL, CLZ --

#[test]
fn emit_mul_32_generates_ops() {
    let mut ctx = make_a32_alu_imm_ctx(false);
    let ops_before = ctx.ctx.operation_count();
    emit_mul_32(&mut ctx);
    assert!(ctx.ctx.operation_count() > ops_before);
}

#[test]
fn emit_clz_32_generates_ops() {
    let mut ctx = make_a32_alu_imm_ctx(false);
    let ops_before = ctx.ctx.operation_count();
    emit_clz_32(&mut ctx);
    assert!(ctx.ctx.operation_count() > ops_before);
}

// -- MOVT --

#[test]
fn emit_movt_32_generates_ops() {
    let mut ctx = make_a32_movt_ctx();
    let ops_before = ctx.ctx.operation_count();
    emit_movt_32(&mut ctx);
    assert!(ctx.ctx.operation_count() > ops_before);
}

// -- Bitfield operations --

#[test]
fn emit_bfc_32_generates_ops() {
    let mut ctx = make_a32_bf_ctx(7, 0);
    let ops_before = ctx.ctx.operation_count();
    emit_bfc_32(&mut ctx);
    assert!(ctx.ctx.operation_count() > ops_before);
}

#[test]
fn emit_bfi_32_generates_ops() {
    let mut ctx = make_a32_bfi_ctx();
    let ops_before = ctx.ctx.operation_count();
    emit_bfi_32(&mut ctx);
    assert!(ctx.ctx.operation_count() > ops_before);
}

#[test]
fn emit_sbfx_32_generates_ops() {
    let mut ctx = make_a32_sbfx_ctx();
    let ops_before = ctx.ctx.operation_count();
    emit_sbfx_32(&mut ctx);
    assert!(ctx.ctx.operation_count() > ops_before);
}

#[test]
fn emit_ubfx_32_generates_ops() {
    let mut ctx = make_a32_sbfx_ctx();
    let ops_before = ctx.ctx.operation_count();
    emit_ubfx_32(&mut ctx);
    assert!(ctx.ctx.operation_count() > ops_before);
}

// -- Reverse operations --

#[test]
fn emit_rbit_32_generates_ops() {
    let mut ctx = make_a32_alu_imm_ctx(false);
    let ops_before = ctx.ctx.operation_count();
    emit_rbit_32(&mut ctx);
    assert!(ctx.ctx.operation_count() > ops_before);
}

#[test]
fn emit_rev_32_generates_ops() {
    let mut ctx = make_a32_alu_imm_ctx(false);
    let ops_before = ctx.ctx.operation_count();
    emit_rev_32(&mut ctx);
    assert!(ctx.ctx.operation_count() > ops_before);
}

#[test]
fn emit_rev16_32_generates_ops() {
    let mut ctx = make_a32_alu_imm_ctx(false);
    let ops_before = ctx.ctx.operation_count();
    emit_rev16_32(&mut ctx);
    assert!(ctx.ctx.operation_count() > ops_before);
}

#[test]
fn emit_revsh_32_generates_ops() {
    let mut ctx = make_a32_alu_imm_ctx(false);
    let ops_before = ctx.ctx.operation_count();
    emit_revsh_32(&mut ctx);
    assert!(ctx.ctx.operation_count() > ops_before);
}

// -- Division --

#[test]
fn emit_sdiv_32_generates_ops() {
    let mut ctx = make_a32_alu_reg_simple_ctx();
    ctx.curr_op = Some(CurrOp::A32(OpCode32AluReg::create(
        InstName::Sdiv,
        0x1000,
        0xE081_0002,
    )));
    let ops_before = ctx.ctx.operation_count();
    emit_sdiv_32(&mut ctx);
    assert!(ctx.ctx.operation_count() > ops_before);
}

#[test]
fn emit_udiv_32_generates_ops() {
    let mut ctx = make_a32_alu_reg_simple_ctx();
    ctx.curr_op = Some(CurrOp::A32(OpCode32AluReg::create(
        InstName::Udiv,
        0x1000,
        0xE081_0002,
    )));
    let ops_before = ctx.ctx.operation_count();
    emit_udiv_32(&mut ctx);
    assert!(ctx.ctx.operation_count() > ops_before);
}

// -- PKH --

#[test]
fn emit_pkh_32_generates_ops() {
    let mut ctx = make_a32_alu_reg_ctx();
    let ops_before = ctx.ctx.operation_count();
    emit_pkh_32(&mut ctx);
    assert!(ctx.ctx.operation_count() > ops_before);
}

// -- Extend operations --

#[test]
fn emit_sxtb_32_generates_ops() {
    let mut ctx = make_a32_ux_ctx();
    let ops_before = ctx.ctx.operation_count();
    emit_sxtb_32(&mut ctx);
    assert!(ctx.ctx.operation_count() > ops_before);
}

#[test]
fn emit_sxth_32_generates_ops() {
    let mut ctx = make_a32_ux_ctx();
    ctx.curr_op = Some(CurrOp::A32(OpCode32AluUx::create(
        InstName::Sxth,
        0x1000,
        0xE6BF_0072,
    )));
    let ops_before = ctx.ctx.operation_count();
    emit_sxth_32(&mut ctx);
    assert!(ctx.ctx.operation_count() > ops_before);
}

#[test]
fn emit_uxtb_32_generates_ops() {
    let mut ctx = make_a32_ux_ctx();
    ctx.curr_op = Some(CurrOp::A32(OpCode32AluUx::create(
        InstName::Uxtb,
        0x1000,
        0xE6EF_0072,
    )));
    let ops_before = ctx.ctx.operation_count();
    emit_uxtb_32(&mut ctx);
    assert!(ctx.ctx.operation_count() > ops_before);
}

#[test]
fn emit_uxth_32_generates_ops() {
    let mut ctx = make_a32_ux_ctx();
    ctx.curr_op = Some(CurrOp::A32(OpCode32AluUx::create(
        InstName::Uxth,
        0x1000,
        0xE6FF_0072,
    )));
    let ops_before = ctx.ctx.operation_count();
    emit_uxth_32(&mut ctx);
    assert!(ctx.ctx.operation_count() > ops_before);
}

#[test]
fn emit_sxtb16_32_generates_ops() {
    let mut ctx = make_a32_ux_ctx();
    ctx.curr_op = Some(CurrOp::A32(OpCode32AluUx::create(
        InstName::Sxtb16,
        0x1000,
        0xE68F_0072,
    )));
    let ops_before = ctx.ctx.operation_count();
    emit_sxtb16_32(&mut ctx);
    assert!(ctx.ctx.operation_count() > ops_before);
}

#[test]
fn emit_uxtb16_32_generates_ops() {
    let mut ctx = make_a32_ux_ctx();
    ctx.curr_op = Some(CurrOp::A32(OpCode32AluUx::create(
        InstName::Uxtb16,
        0x1000,
        0xE6CF_0072,
    )));
    let ops_before = ctx.ctx.operation_count();
    emit_uxtb16_32(&mut ctx);
    assert!(ctx.ctx.operation_count() > ops_before);
}

// -- Saturation --

#[test]
fn emit_ssat_32_generates_ops() {
    let mut ctx = make_a32_ssat_ctx();
    let ops_before = ctx.ctx.operation_count();
    emit_ssat_32(&mut ctx);
    assert!(ctx.ctx.operation_count() > ops_before);
}

#[test]
fn emit_usat_32_generates_ops() {
    let mut ctx = make_a32_ssat_ctx();
    ctx.curr_op = Some(CurrOp::A32(OpCode32Sat::create(
        InstName::Usat,
        0x1000,
        0xE6EF_0011,
    )));
    let ops_before = ctx.ctx.operation_count();
    emit_usat_32(&mut ctx);
    assert!(ctx.ctx.operation_count() > ops_before);
}

#[test]
fn emit_ssat16_32_generates_ops() {
    let mut ctx = make_a32_ssat16_ctx();
    let ops_before = ctx.ctx.operation_count();
    emit_ssat16_32(&mut ctx);
    assert!(ctx.ctx.operation_count() > ops_before);
}

#[test]
fn emit_usat16_32_generates_ops() {
    let mut ctx = make_a32_ssat16_ctx();
    ctx.curr_op = Some(CurrOp::A32(OpCode32Sat16::create(
        InstName::Usat16,
        0x1000,
        0xE6E0_0F31,
    )));
    let ops_before = ctx.ctx.operation_count();
    emit_usat16_32(&mut ctx);
    assert!(ctx.ctx.operation_count() > ops_before);
}

// -- Packed byte add/sub --

#[test]
fn emit_sadd8_32_generates_ops() {
    let mut ctx = make_a32_alu_reg_simple_ctx();
    ctx.curr_op = Some(CurrOp::A32(OpCode32AluReg::create(
        InstName::Sadd8,
        0x1000,
        0xE081_0002,
    )));
    let ops_before = ctx.ctx.operation_count();
    emit_sadd8_32(&mut ctx);
    assert!(ctx.ctx.operation_count() > ops_before);
}

#[test]
fn emit_ssub8_32_generates_ops() {
    let mut ctx = make_a32_alu_reg_simple_ctx();
    ctx.curr_op = Some(CurrOp::A32(OpCode32AluReg::create(
        InstName::Ssub8,
        0x1000,
        0xE081_0002,
    )));
    let ops_before = ctx.ctx.operation_count();
    emit_ssub8_32(&mut ctx);
    assert!(ctx.ctx.operation_count() > ops_before);
}

#[test]
fn emit_uadd8_32_generates_ops() {
    let mut ctx = make_a32_alu_reg_simple_ctx();
    ctx.curr_op = Some(CurrOp::A32(OpCode32AluReg::create(
        InstName::Uadd8,
        0x1000,
        0xE081_0002,
    )));
    let ops_before = ctx.ctx.operation_count();
    emit_uadd8_32(&mut ctx);
    assert!(ctx.ctx.operation_count() > ops_before);
}

#[test]
fn emit_usub8_32_generates_ops() {
    let mut ctx = make_a32_alu_reg_simple_ctx();
    ctx.curr_op = Some(CurrOp::A32(OpCode32AluReg::create(
        InstName::Usub8,
        0x1000,
        0xE081_0002,
    )));
    let ops_before = ctx.ctx.operation_count();
    emit_usub8_32(&mut ctx);
    assert!(ctx.ctx.operation_count() > ops_before);
}

// -- Halving byte add/sub --

#[test]
fn emit_shadd8_32_generates_ops() {
    let mut ctx = make_a32_alu_reg_simple_ctx();
    ctx.curr_op = Some(CurrOp::A32(OpCode32AluReg::create(
        InstName::Shadd8,
        0x1000,
        0xE081_0002,
    )));
    let ops_before = ctx.ctx.operation_count();
    emit_shadd8_32(&mut ctx);
    assert!(ctx.ctx.operation_count() > ops_before);
}

#[test]
fn emit_shsub8_32_generates_ops() {
    let mut ctx = make_a32_alu_reg_simple_ctx();
    ctx.curr_op = Some(CurrOp::A32(OpCode32AluReg::create(
        InstName::Shsub8,
        0x1000,
        0xE081_0002,
    )));
    let ops_before = ctx.ctx.operation_count();
    emit_shsub8_32(&mut ctx);
    assert!(ctx.ctx.operation_count() > ops_before);
}

#[test]
fn emit_uhadd8_32_generates_ops() {
    let mut ctx = make_a32_alu_reg_simple_ctx();
    ctx.curr_op = Some(CurrOp::A32(OpCode32AluReg::create(
        InstName::Uhadd8,
        0x1000,
        0xE081_0002,
    )));
    let ops_before = ctx.ctx.operation_count();
    emit_uhadd8_32(&mut ctx);
    assert!(ctx.ctx.operation_count() > ops_before);
}

#[test]
fn emit_uhsub8_32_generates_ops() {
    let mut ctx = make_a32_alu_reg_simple_ctx();
    ctx.curr_op = Some(CurrOp::A32(OpCode32AluReg::create(
        InstName::Uhsub8,
        0x1000,
        0xE081_0002,
    )));
    let ops_before = ctx.ctx.operation_count();
    emit_uhsub8_32(&mut ctx);
    assert!(ctx.ctx.operation_count() > ops_before);
}

// -- SEL --

#[test]
fn emit_sel_32_generates_ops() {
    let mut ctx = make_a32_alu_reg_simple_ctx();
    ctx.curr_op = Some(CurrOp::A32(OpCode32AluReg::create(
        InstName::Sel,
        0x1000,
        0xE081_0002,
    )));
    let ops_before = ctx.ctx.operation_count();
    emit_sel_32(&mut ctx);
    assert!(ctx.ctx.operation_count() > ops_before);
}

// -- Saturating packed --

#[test]
fn emit_qadd16_32_generates_ops() {
    let mut ctx = make_a32_alu_reg_simple_ctx();
    ctx.curr_op = Some(CurrOp::A32(OpCode32AluReg::create(
        InstName::Qadd16,
        0x1000,
        0xE081_0002,
    )));
    let ops_before = ctx.ctx.operation_count();
    emit_qadd16_32(&mut ctx);
    assert!(ctx.ctx.operation_count() > ops_before);
}

#[test]
fn emit_uqadd16_32_generates_ops() {
    let mut ctx = make_a32_alu_reg_simple_ctx();
    ctx.curr_op = Some(CurrOp::A32(OpCode32AluReg::create(
        InstName::Uqadd16,
        0x1000,
        0xE081_0002,
    )));
    let ops_before = ctx.ctx.operation_count();
    emit_uqadd16_32(&mut ctx);
    assert!(ctx.ctx.operation_count() > ops_before);
}

#[test]
fn emit_uqadd8_32_generates_ops() {
    let mut ctx = make_a32_alu_reg_simple_ctx();
    ctx.curr_op = Some(CurrOp::A32(OpCode32AluReg::create(
        InstName::Uqadd8,
        0x1000,
        0xE081_0002,
    )));
    let ops_before = ctx.ctx.operation_count();
    emit_uqadd8_32(&mut ctx);
    assert!(ctx.ctx.operation_count() > ops_before);
}

#[test]
fn emit_uqsub16_32_generates_ops() {
    let mut ctx = make_a32_alu_reg_simple_ctx();
    ctx.curr_op = Some(CurrOp::A32(OpCode32AluReg::create(
        InstName::Uqsub16,
        0x1000,
        0xE081_0002,
    )));
    let ops_before = ctx.ctx.operation_count();
    emit_uqsub16_32(&mut ctx);
    assert!(ctx.ctx.operation_count() > ops_before);
}

#[test]
fn emit_uqsub8_32_generates_ops() {
    let mut ctx = make_a32_alu_reg_simple_ctx();
    ctx.curr_op = Some(CurrOp::A32(OpCode32AluReg::create(
        InstName::Uqsub8,
        0x1000,
        0xE081_0002,
    )));
    let ops_before = ctx.ctx.operation_count();
    emit_uqsub8_32(&mut ctx);
    assert!(ctx.ctx.operation_count() > ops_before);
}

// =========================================================================
// Move tests (MOVK, MOVN, MOVZ)
// =========================================================================

/// MOVZ X0, #0x1234 => sf=1, opc=10, hw=0, imm16=0x1234, Rd=0
/// Encoding: `1_10_100101_00_0001001000110100_00000`
fn make_a64_movz_ctx() -> ArmEmitterContext {
    let mut ctx = ArmEmitterContext::new(0x1000, true, false, Aarch32Mode::User, false);
    // MOVZ X0, #0x1234 => 0xD2824680
    let op = OpCodeMov::create(InstName::Movz, 0x1000, 0xD280_2468);
    ctx.curr_op = Some(CurrOp::A64(op));
    ctx
}

fn make_a64_movn_ctx() -> ArmEmitterContext {
    let mut ctx = ArmEmitterContext::new(0x1000, true, false, Aarch32Mode::User, false);
    // MOVN X0, #0 => 0x92800000
    let op = OpCodeMov::create(InstName::Movn, 0x1000, 0x9280_0000);
    ctx.curr_op = Some(CurrOp::A64(op));
    ctx
}

fn make_a64_movk_ctx() -> ArmEmitterContext {
    let mut ctx = ArmEmitterContext::new(0x1000, true, false, Aarch32Mode::User, false);
    // MOVK X0, #0x5678 => 0xF2A0ACF0 (hw=1, imm16=0x5678)
    let op = OpCodeMov::create(InstName::Movk, 0x1000, 0xF2A0_ACF0);
    ctx.curr_op = Some(CurrOp::A64(op));
    ctx
}

#[test]
fn emit_movz_generates_ops() {
    let mut ctx = make_a64_movz_ctx();
    let ops_before = ctx.ctx.operation_count();
    emit_movz(&mut ctx);
    assert!(ctx.ctx.operation_count() > ops_before);
}

#[test]
fn emit_movn_generates_ops() {
    let mut ctx = make_a64_movn_ctx();
    let ops_before = ctx.ctx.operation_count();
    emit_movn(&mut ctx);
    assert!(ctx.ctx.operation_count() > ops_before);
}

#[test]
fn emit_movk_generates_ops() {
    let mut ctx = make_a64_movk_ctx();
    let ops_before = ctx.ctx.operation_count();
    emit_movk(&mut ctx);
    assert!(ctx.ctx.operation_count() > ops_before);
}

// =========================================================================
// Csel tests (CSEL, CSINC, CSINV, CSNEG)
// =========================================================================

/// CSEL X0, X1, X2, EQ => sf=1, op=0, S=0, Rm=2, cond=0000, op2=00, Rn=1, Rd=0
/// Encoding: `1_0_0_11010100_00010_0000_00_00001_00000`
fn make_a64_csel_ctx() -> ArmEmitterContext {
    let mut ctx = ArmEmitterContext::new(0x1000, true, false, Aarch32Mode::User, false);
    // CSEL X0, X1, X2, EQ => 0x9A820020
    let op = OpCodeCsel::create(InstName::Csel, 0x1000, 0x9A82_0020);
    ctx.curr_op = Some(CurrOp::A64(op));
    ctx
}

#[test]
fn emit_csel_generates_ops() {
    let mut ctx = make_a64_csel_ctx();
    let ops_before = ctx.ctx.operation_count();
    emit_csel(&mut ctx);
    assert!(ctx.ctx.operation_count() > ops_before);
}

#[test]
fn emit_csinc_generates_ops() {
    let mut ctx = make_a64_csel_ctx();
    let ops_before = ctx.ctx.operation_count();
    emit_csinc(&mut ctx);
    assert!(ctx.ctx.operation_count() > ops_before);
}

#[test]
fn emit_csinv_generates_ops() {
    let mut ctx = make_a64_csel_ctx();
    let ops_before = ctx.ctx.operation_count();
    emit_csinv(&mut ctx);
    assert!(ctx.ctx.operation_count() > ops_before);
}

#[test]
fn emit_csneg_generates_ops() {
    let mut ctx = make_a64_csel_ctx();
    let ops_before = ctx.ctx.operation_count();
    emit_csneg(&mut ctx);
    assert!(ctx.ctx.operation_count() > ops_before);
}

// =========================================================================
// Ccmp tests (CCMN, CCMP)
// =========================================================================

/// CCMP X1, #5, #0, EQ => sf=1, op=1, S=1, imm5=00101, cond=0000, Rn=00001, o2=0, nzcv=0000
/// Encoding: `1_1_1_11010010_00101_0000_10_00001_0_0000`
fn make_a64_ccmp_imm_ctx() -> ArmEmitterContext {
    let mut ctx = ArmEmitterContext::new(0x1000, true, false, Aarch32Mode::User, false);
    // CCMP X1, #5, #0, EQ => 0xFA450820
    let op = OpCodeCcmpImm::create(InstName::Ccmp, 0x1000, 0xFA45_0820);
    ctx.curr_op = Some(CurrOp::A64(op));
    ctx
}

fn make_a64_ccmp_reg_ctx() -> ArmEmitterContext {
    let mut ctx = ArmEmitterContext::new(0x1000, true, false, Aarch32Mode::User, false);
    // CCMP X1, X2, #0, EQ => 0xFA420020
    let op = OpCodeCcmpReg::create(InstName::Ccmp, 0x1000, 0xFA42_0020);
    ctx.curr_op = Some(CurrOp::A64(op));
    ctx
}

#[test]
fn emit_ccmp_imm_generates_ops() {
    let mut ctx = make_a64_ccmp_imm_ctx();
    let ops_before = ctx.ctx.operation_count();
    emit_ccmp(&mut ctx);
    assert!(ctx.ctx.operation_count() > ops_before);
}

#[test]
fn emit_ccmn_imm_generates_ops() {
    let mut ctx = make_a64_ccmp_imm_ctx();
    let ops_before = ctx.ctx.operation_count();
    emit_ccmn(&mut ctx);
    assert!(ctx.ctx.operation_count() > ops_before);
}

#[test]
fn emit_ccmp_reg_generates_ops() {
    let mut ctx = make_a64_ccmp_reg_ctx();
    let ops_before = ctx.ctx.operation_count();
    emit_ccmp(&mut ctx);
    assert!(ctx.ctx.operation_count() > ops_before);
}

#[test]
fn emit_ccmn_reg_generates_ops() {
    let mut ctx = make_a64_ccmp_reg_ctx();
    let ops_before = ctx.ctx.operation_count();
    emit_ccmn(&mut ctx);
    assert!(ctx.ctx.operation_count() > ops_before);
}

// =========================================================================
// Div tests (SDIV, UDIV)
// =========================================================================

/// SDIV X0, X1, X2 => sf=1, 0011010110, Rm=00010, 000011, Rn=00001, Rd=00000
fn make_a64_sdiv_ctx() -> ArmEmitterContext {
    let mut ctx = ArmEmitterContext::new(0x1000, true, false, Aarch32Mode::User, false);
    // SDIV X0, X1, X2 => 0x9AC20C20
    let op = OpCodeAluBinary::create(InstName::Sdiv, 0x1000, 0x9AC2_0C20);
    ctx.curr_op = Some(CurrOp::A64(op));
    ctx
}

fn make_a64_udiv_ctx() -> ArmEmitterContext {
    let mut ctx = ArmEmitterContext::new(0x1000, true, false, Aarch32Mode::User, false);
    // UDIV X0, X1, X2 => 0x9AC20820
    let op = OpCodeAluBinary::create(InstName::Udiv, 0x1000, 0x9AC2_0820);
    ctx.curr_op = Some(CurrOp::A64(op));
    ctx
}

#[test]
fn emit_sdiv_generates_ops() {
    let mut ctx = make_a64_sdiv_ctx();
    let ops_before = ctx.ctx.operation_count();
    emit_sdiv(&mut ctx);
    assert!(ctx.ctx.operation_count() > ops_before);
}

#[test]
fn emit_udiv_generates_ops() {
    let mut ctx = make_a64_udiv_ctx();
    let ops_before = ctx.ctx.operation_count();
    emit_udiv(&mut ctx);
    assert!(ctx.ctx.operation_count() > ops_before);
}

// =========================================================================
// Mul tests (MADD, MSUB, SMADDL, SMSUBL, UMADDL, UMSUBL, SMULH, UMULH)
// =========================================================================

/// MADD X0, X1, X2, X3 => sf=1, `00_11011_000`, Rm=00010, o0=0, Ra=00011, Rn=00001, Rd=00000
fn make_a64_mul_ctx() -> ArmEmitterContext {
    let mut ctx = ArmEmitterContext::new(0x1000, true, false, Aarch32Mode::User, false);
    // MADD X0, X1, X2, X3 => 0x9B020C20
    let op = OpCodeMul::create(InstName::Madd, 0x1000, 0x9B02_0C20);
    ctx.curr_op = Some(CurrOp::A64(op));
    ctx
}

#[test]
fn emit_madd_generates_ops() {
    let mut ctx = make_a64_mul_ctx();
    let ops_before = ctx.ctx.operation_count();
    emit_madd(&mut ctx);
    assert!(ctx.ctx.operation_count() > ops_before);
}

#[test]
fn emit_msub_generates_ops() {
    let mut ctx = make_a64_mul_ctx();
    let ops_before = ctx.ctx.operation_count();
    emit_msub(&mut ctx);
    assert!(ctx.ctx.operation_count() > ops_before);
}

#[test]
fn emit_smaddl_generates_ops() {
    let mut ctx = make_a64_mul_ctx();
    let ops_before = ctx.ctx.operation_count();
    emit_smaddl(&mut ctx);
    assert!(ctx.ctx.operation_count() > ops_before);
}

#[test]
fn emit_smsubl_generates_ops() {
    let mut ctx = make_a64_mul_ctx();
    let ops_before = ctx.ctx.operation_count();
    emit_smsubl(&mut ctx);
    assert!(ctx.ctx.operation_count() > ops_before);
}

#[test]
fn emit_umaddl_generates_ops() {
    let mut ctx = make_a64_mul_ctx();
    let ops_before = ctx.ctx.operation_count();
    emit_umaddl(&mut ctx);
    assert!(ctx.ctx.operation_count() > ops_before);
}

#[test]
fn emit_umsubl_generates_ops() {
    let mut ctx = make_a64_mul_ctx();
    let ops_before = ctx.ctx.operation_count();
    emit_umsubl(&mut ctx);
    assert!(ctx.ctx.operation_count() > ops_before);
}

#[test]
fn emit_smulh_generates_ops() {
    let mut ctx = make_a64_mul_ctx();
    let ops_before = ctx.ctx.operation_count();
    emit_smulh(&mut ctx);
    assert!(ctx.ctx.operation_count() > ops_before);
}

#[test]
fn emit_umulh_generates_ops() {
    let mut ctx = make_a64_mul_ctx();
    let ops_before = ctx.ctx.operation_count();
    emit_umulh(&mut ctx);
    assert!(ctx.ctx.operation_count() > ops_before);
}

// =========================================================================
// Bfm tests (BFM, SBFM, UBFM)
// =========================================================================

/// BFM X0, X1, #4, #7 => sf=1, opc=01, 100110, N=1, immr=000100, imms=000111, Rn=00001, Rd=00000
/// This encodes pos=7, shift=4, which means pos >= shift => BFXIL path
fn make_a64_bfm_ctx() -> ArmEmitterContext {
    let mut ctx = ArmEmitterContext::new(0x1000, true, false, Aarch32Mode::User, false);
    // BFM X0, X1, #4, #7 => 0xB3441C20
    let op = OpCodeBfm::create(InstName::Bfm, 0x1000, 0xB344_1C20);
    ctx.curr_op = Some(CurrOp::A64(op));
    ctx
}

/// BFM X0, X1, #60, #3 => pos=3 < shift=60 => BFI path
fn make_a64_bfm_bfi_ctx() -> ArmEmitterContext {
    let mut ctx = ArmEmitterContext::new(0x1000, true, false, Aarch32Mode::User, false);
    // BFM X0, X1, #60, #3 => immr=60=0x3C, imms=3=0x03
    // encoding: 1_01_100110_1_111100_000011_00001_00000
    let op = OpCodeBfm::create(InstName::Bfm, 0x1000, 0xB37C_0C20);
    ctx.curr_op = Some(CurrOp::A64(op));
    ctx
}

/// SBFM X0, X1, #0, #7 => SXTB (pos=7, shift=0)
fn make_a64_sbfm_sxtb_ctx() -> ArmEmitterContext {
    let mut ctx = ArmEmitterContext::new(0x1000, true, false, Aarch32Mode::User, false);
    // SBFM X0, X1, #0, #7 => 0x93401C20
    let op = OpCodeBfm::create(InstName::Sbfm, 0x1000, 0x9340_1C20);
    ctx.curr_op = Some(CurrOp::A64(op));
    ctx
}

/// SBFM X0, X1, #4, #63 => ASR X0, X1, #4 (pos+1 == `bits_count`)
fn make_a64_sbfm_asr_ctx() -> ArmEmitterContext {
    let mut ctx = ArmEmitterContext::new(0x1000, true, false, Aarch32Mode::User, false);
    // SBFM X0, X1, #4, #63 => immr=4, imms=63=0x3F
    // encoding: 1_00_100110_1_000100_111111_00001_00000
    let op = OpCodeBfm::create(InstName::Sbfm, 0x1000, 0x9344_FC20);
    ctx.curr_op = Some(CurrOp::A64(op));
    ctx
}

/// UBFM X0, X1, #4, #63 => LSR X0, X1, #4 (pos+1 == `bits_count`)
fn make_a64_ubfm_lsr_ctx() -> ArmEmitterContext {
    let mut ctx = ArmEmitterContext::new(0x1000, true, false, Aarch32Mode::User, false);
    // UBFM X0, X1, #4, #63 => 0xD344FC20
    let op = OpCodeBfm::create(InstName::Ubfm, 0x1000, 0xD344_FC20);
    ctx.curr_op = Some(CurrOp::A64(op));
    ctx
}

/// UBFM X0, X1, #0, #7 => UXTB
fn make_a64_ubfm_uxtb_ctx() -> ArmEmitterContext {
    let mut ctx = ArmEmitterContext::new(0x1000, true, false, Aarch32Mode::User, false);
    // UBFM X0, X1, #0, #7 => 0xD3401C20
    let op = OpCodeBfm::create(InstName::Ubfm, 0x1000, 0xD340_1C20);
    ctx.curr_op = Some(CurrOp::A64(op));
    ctx
}

#[test]
fn emit_bfm_bfxil_generates_ops() {
    let mut ctx = make_a64_bfm_ctx();
    let ops_before = ctx.ctx.operation_count();
    emit_bfm(&mut ctx);
    assert!(ctx.ctx.operation_count() > ops_before);
}

#[test]
fn emit_bfm_bfi_generates_ops() {
    let mut ctx = make_a64_bfm_bfi_ctx();
    let ops_before = ctx.ctx.operation_count();
    emit_bfm(&mut ctx);
    assert!(ctx.ctx.operation_count() > ops_before);
}

#[test]
fn emit_sbfm_sxtb_generates_ops() {
    let mut ctx = make_a64_sbfm_sxtb_ctx();
    let ops_before = ctx.ctx.operation_count();
    emit_sbfm(&mut ctx);
    assert!(ctx.ctx.operation_count() > ops_before);
}

#[test]
fn emit_sbfm_asr_generates_ops() {
    let mut ctx = make_a64_sbfm_asr_ctx();
    let ops_before = ctx.ctx.operation_count();
    emit_sbfm(&mut ctx);
    assert!(ctx.ctx.operation_count() > ops_before);
}

#[test]
fn emit_ubfm_lsr_generates_ops() {
    let mut ctx = make_a64_ubfm_lsr_ctx();
    let ops_before = ctx.ctx.operation_count();
    emit_ubfm(&mut ctx);
    assert!(ctx.ctx.operation_count() > ops_before);
}

#[test]
fn emit_ubfm_uxtb_generates_ops() {
    let mut ctx = make_a64_ubfm_uxtb_ctx();
    let ops_before = ctx.ctx.operation_count();
    emit_ubfm(&mut ctx);
    assert!(ctx.ctx.operation_count() > ops_before);
}

// =========================================================================
// Mul32 helpers + tests
// =========================================================================

/// MLA R0, R1, R2, R3 (no S, no halfword flags, no rounding).
/// Encoding: cond=AL, `opcode=0000_001`, S=0, Rd=0, Ra=3, Rm=2, 1001, Rn=1
/// Bits: 31:28=E, 27:21=0000001, 20=S, 19:16=Rd, 15:12=Ra, 11:8=Rm, 7:4=1001, 3:0=Rn
fn make_a32_mla_ctx(set_flags: bool) -> ArmEmitterContext {
    let mut ctx = ArmEmitterContext::new(0x1000, true, false, Aarch32Mode::User, false);
    let s_bit: u32 = if set_flags { 1 << 20 } else { 0 };
    // MLA: cond=1110, 0000_001 S Rd Ra Rm 1001 Rn
    // Rd=0(bits 19:16), Ra=3(bits 15:12), Rm=2(bits 11:8), Rn=1(bits 3:0)
    let raw: u32 = (0xE020_0091 | s_bit) | (3 << 12) | (2 << 8) | 1;
    let op = OpCode32AluMla::create(InstName::Mla, 0x1000, raw);
    ctx.curr_op = Some(CurrOp::A32(op));
    ctx
}

/// MLS R0, R1, R2, R3.
fn make_a32_mls_ctx() -> ArmEmitterContext {
    let mut ctx = ArmEmitterContext::new(0x1000, true, false, Aarch32Mode::User, false);
    let raw: u32 = 0xE060_0091 | (3 << 12) | (2 << 8) | 1;
    let op = OpCode32AluMla::create(InstName::Mls, 0x1000, raw);
    ctx.curr_op = Some(CurrOp::A32(op));
    ctx
}

/// SMMUL R0, R1, R2 (Ra=0xF means no accumulate).
fn make_a32_smmul_ctx() -> ArmEmitterContext {
    let mut ctx = ArmEmitterContext::new(0x1000, true, false, Aarch32Mode::User, false);
    // Rd=0, Ra=0xF, Rm=2, Rn=1, R=0
    let raw: u32 = 0xE750_0011 | (0xF << 12) | (2 << 8) | 1;
    let op = OpCode32AluMla::create(InstName::Smmul, 0x1000, raw);
    ctx.curr_op = Some(CurrOp::A32(op));
    ctx
}

/// SMMLA R0, R1, R2, R3.
fn make_a32_smmla_ctx() -> ArmEmitterContext {
    let mut ctx = ArmEmitterContext::new(0x1000, true, false, Aarch32Mode::User, false);
    let raw: u32 = 0xE750_0011 | (3 << 12) | (2 << 8) | 1;
    let op = OpCode32AluMla::create(InstName::Smmla, 0x1000, raw);
    ctx.curr_op = Some(CurrOp::A32(op));
    ctx
}

/// SMLA (`n_high=0`, `m_high=0)`: SMLABB R0, R1, R2, R3.
fn make_a32_smla_bb_ctx() -> ArmEmitterContext {
    let mut ctx = ArmEmitterContext::new(0x1000, true, false, Aarch32Mode::User, false);
    // bits[6]=m_high=0, bits[5]=n_high=0
    let raw: u32 = 0xE100_0080 | (3 << 12) | (2 << 8) | 1;
    let op = OpCode32AluMla::create(InstName::Smla__, 0x1000, raw);
    ctx.curr_op = Some(CurrOp::A32(op));
    ctx
}

/// SMULL R0(lo), R4(hi), R1, R2.
fn make_a32_smull_ctx(set_flags: bool) -> ArmEmitterContext {
    let mut ctx = ArmEmitterContext::new(0x1000, true, false, Aarch32Mode::User, false);
    let s_bit: u32 = if set_flags { 1 << 20 } else { 0 };
    // SMULL: RdHi=bits[19:16], RdLo=bits[15:12], Rm=bits[11:8], Rn=bits[3:0]
    let raw: u32 = (0xE0C0_0090 | s_bit | (4 << 16)) | (2 << 8) | 1;
    let op = OpCode32AluUmull::create(InstName::Smull, 0x1000, raw);
    ctx.curr_op = Some(CurrOp::A32(op));
    ctx
}

/// UMULL R0(lo), R4(hi), R1, R2.
fn make_a32_umull_ctx() -> ArmEmitterContext {
    let mut ctx = ArmEmitterContext::new(0x1000, true, false, Aarch32Mode::User, false);
    let raw: u32 = (0xE080_0090 | (4 << 16)) | (2 << 8) | 1;
    let op = OpCode32AluUmull::create(InstName::Umull, 0x1000, raw);
    ctx.curr_op = Some(CurrOp::A32(op));
    ctx
}

/// SMLAL R0(lo), R4(hi), R1, R2.
fn make_a32_smlal_ctx() -> ArmEmitterContext {
    let mut ctx = ArmEmitterContext::new(0x1000, true, false, Aarch32Mode::User, false);
    let raw: u32 = (0xE0E0_0090 | (4 << 16)) | (2 << 8) | 1;
    let op = OpCode32AluUmull::create(InstName::Smlal, 0x1000, raw);
    ctx.curr_op = Some(CurrOp::A32(op));
    ctx
}

/// UMLAL R0(lo), R4(hi), R1, R2.
fn make_a32_umlal_ctx() -> ArmEmitterContext {
    let mut ctx = ArmEmitterContext::new(0x1000, true, false, Aarch32Mode::User, false);
    let raw: u32 = (0xE0A0_0090 | (4 << 16)) | (2 << 8) | 1;
    let op = OpCode32AluUmull::create(InstName::Umlal, 0x1000, raw);
    ctx.curr_op = Some(CurrOp::A32(op));
    ctx
}

/// UMAAL R0(lo), R4(hi), R1, R2.
fn make_a32_umaal_ctx() -> ArmEmitterContext {
    let mut ctx = ArmEmitterContext::new(0x1000, true, false, Aarch32Mode::User, false);
    let raw: u32 = (0xE040_0090 | (4 << 16)) | (2 << 8) | 1;
    let op = OpCode32AluUmull::create(InstName::Umaal, 0x1000, raw);
    ctx.curr_op = Some(CurrOp::A32(op));
    ctx
}

/// SMULBB R0, R1, R2 (`n_high=0`, `m_high=0`).
fn make_a32_smul_bb_ctx() -> ArmEmitterContext {
    let mut ctx = ArmEmitterContext::new(0x1000, true, false, Aarch32Mode::User, false);
    // SMUL__: bits[6]=m_high=0, bits[5]=n_high=0
    let raw: u32 = 0xE160_0080 | (2 << 8) | 1;
    let op = OpCode32AluMla::create(InstName::Smul__, 0x1000, raw);
    ctx.curr_op = Some(CurrOp::A32(op));
    ctx
}

/// SMULWB R0, R1, R2 (`m_high=0`).
fn make_a32_smulw_b_ctx() -> ArmEmitterContext {
    let mut ctx = ArmEmitterContext::new(0x1000, true, false, Aarch32Mode::User, false);
    let raw: u32 = 0xE120_00A0 | (2 << 8) | 1;
    let op = OpCode32AluMla::create(InstName::Smulw_, 0x1000, raw);
    ctx.curr_op = Some(CurrOp::A32(op));
    ctx
}

/// SMLAWB R0, R1, R2, R3 (`m_high=0`).
fn make_a32_smlaw_b_ctx() -> ArmEmitterContext {
    let mut ctx = ArmEmitterContext::new(0x1000, true, false, Aarch32Mode::User, false);
    let raw: u32 = 0xE120_0080 | (3 << 12) | (2 << 8) | 1;
    let op = OpCode32AluMla::create(InstName::Smlaw_, 0x1000, raw);
    ctx.curr_op = Some(CurrOp::A32(op));
    ctx
}

/// SMLALBB R0(lo), R4(hi), R1, R2 (`n_high=0`, `m_high=0`).
fn make_a32_smlal_bb_ctx() -> ArmEmitterContext {
    let mut ctx = ArmEmitterContext::new(0x1000, true, false, Aarch32Mode::User, false);
    let raw: u32 = (0xE140_0080 | (4 << 16)) | (2 << 8) | 1;
    let op = OpCode32AluUmull::create(InstName::Smlal__, 0x1000, raw);
    ctx.curr_op = Some(CurrOp::A32(op));
    ctx
}

// -- MLA / MLS --

#[test]
fn emit_mla_32_generates_ops() {
    let mut ctx = make_a32_mla_ctx(false);
    let ops_before = ctx.ctx.operation_count();
    emit_mla_32(&mut ctx);
    assert!(ctx.ctx.operation_count() > ops_before);
}

#[test]
fn emit_mla_32_with_flags_generates_ops() {
    let mut ctx = make_a32_mla_ctx(true);
    let ops_before = ctx.ctx.operation_count();
    emit_mla_32(&mut ctx);
    assert!(ctx.ctx.operation_count() > ops_before);
}

#[test]
fn emit_mls_32_generates_ops() {
    let mut ctx = make_a32_mls_ctx();
    let ops_before = ctx.ctx.operation_count();
    emit_mls_32(&mut ctx);
    assert!(ctx.ctx.operation_count() > ops_before);
}

// -- SMMLA / SMMLS / SMMUL --

#[test]
fn emit_smmul_32_generates_ops() {
    let mut ctx = make_a32_smmul_ctx();
    let ops_before = ctx.ctx.operation_count();
    emit_smmul_32(&mut ctx);
    assert!(ctx.ctx.operation_count() > ops_before);
}

#[test]
fn emit_smmla_32_generates_ops() {
    let mut ctx = make_a32_smmla_ctx();
    let ops_before = ctx.ctx.operation_count();
    emit_smmla_32(&mut ctx);
    assert!(ctx.ctx.operation_count() > ops_before);
}

#[test]
fn emit_smmls_32_generates_ops() {
    let mut ctx = make_a32_smmla_ctx();
    let ops_before = ctx.ctx.operation_count();
    emit_smmls_32(&mut ctx);
    assert!(ctx.ctx.operation_count() > ops_before);
}

// -- SMLA__ / SMUL__ --

#[test]
fn emit_smla_hh_32_generates_ops() {
    let mut ctx = make_a32_smla_bb_ctx();
    let ops_before = ctx.ctx.operation_count();
    emit_smla_hh_32(&mut ctx);
    assert!(ctx.ctx.operation_count() > ops_before);
}

#[test]
fn emit_smul_hh_32_generates_ops() {
    let mut ctx = make_a32_smul_bb_ctx();
    let ops_before = ctx.ctx.operation_count();
    emit_smul_hh_32(&mut ctx);
    assert!(ctx.ctx.operation_count() > ops_before);
}

// -- SMULW / SMLAW --

#[test]
fn emit_smulw_h_32_generates_ops() {
    let mut ctx = make_a32_smulw_b_ctx();
    let ops_before = ctx.ctx.operation_count();
    emit_smulw_h_32(&mut ctx);
    assert!(ctx.ctx.operation_count() > ops_before);
}

#[test]
fn emit_smlaw_h_32_generates_ops() {
    let mut ctx = make_a32_smlaw_b_ctx();
    let ops_before = ctx.ctx.operation_count();
    emit_smlaw_h_32(&mut ctx);
    assert!(ctx.ctx.operation_count() > ops_before);
}

// -- SMULL / UMULL --

#[test]
fn emit_smull_32_generates_ops() {
    let mut ctx = make_a32_smull_ctx(false);
    let ops_before = ctx.ctx.operation_count();
    emit_smull_32(&mut ctx);
    assert!(ctx.ctx.operation_count() > ops_before);
}

#[test]
fn emit_umull_32_generates_ops() {
    let mut ctx = make_a32_umull_ctx();
    let ops_before = ctx.ctx.operation_count();
    emit_umull_32(&mut ctx);
    assert!(ctx.ctx.operation_count() > ops_before);
}

// -- SMLAL / UMLAL / UMAAL / SMLAL__ --

#[test]
fn emit_smlal_32_generates_ops() {
    let mut ctx = make_a32_smlal_ctx();
    let ops_before = ctx.ctx.operation_count();
    emit_smlal_32(&mut ctx);
    assert!(ctx.ctx.operation_count() > ops_before);
}

#[test]
fn emit_umlal_32_generates_ops() {
    let mut ctx = make_a32_umlal_ctx();
    let ops_before = ctx.ctx.operation_count();
    emit_umlal_32(&mut ctx);
    assert!(ctx.ctx.operation_count() > ops_before);
}

#[test]
fn emit_umaal_32_generates_ops() {
    let mut ctx = make_a32_umaal_ctx();
    let ops_before = ctx.ctx.operation_count();
    emit_umaal_32(&mut ctx);
    assert!(ctx.ctx.operation_count() > ops_before);
}

#[test]
fn emit_smlal_hh_32_generates_ops() {
    let mut ctx = make_a32_smlal_bb_ctx();
    let ops_before = ctx.ctx.operation_count();
    emit_smlal_hh_32(&mut ctx);
    assert!(ctx.ctx.operation_count() > ops_before);
}

// The regenerated A64 decode table (§7 #38) routes the SIMD/FP `LDR (literal)`
// form to `InstName::Ldr_Literal` via `OpCodeSimdMemLit` (as the reference does),
// where the old widened table decoded it inconsistently. `emit_ldr_literal` must
// therefore accept the `SimdMemLit` variant (C# reads the shared `IOpCodeLit`),
// loading into the vector register file, and `opc == 3` must be reserved.
#[test]
fn emit_ldr_literal_handles_simd_literal() {
    use crate::decoders::{OpCode, OpCodeSimdMemLit, OpCodeTable};
    use crate::instructions::emit_ldr_literal;

    // LDR Q0, #0x10 -> opc=10 (128-bit), imm19=0x8, Rt=0 => 0x9C000100
    let mut ctx = ArmEmitterContext::new(0x1000, true, false, Aarch32Mode::User, false);
    let op = OpCodeSimdMemLit::create(InstName::Ldr_Literal, 0x1000, 0x9C00_0100);
    assert!(matches!(op, OpCode::SimdMemLit(_)));
    ctx.curr_op = Some(CurrOp::A64(op));
    let ops_before = ctx.ctx.operation_count();
    emit_ldr_literal(&mut ctx); // must not panic on the SimdMemLit variant
    assert!(ctx.ctx.operation_count() > ops_before);

    // opc == 3 (bits[31:30] = 11) is reserved: the constructor demotes to Undefined
    // so the table lookup routes it to the trap, not a size-5 vector load.
    let reserved = OpCodeSimdMemLit::create(InstName::Ldr_Literal, 0x1000, 0xDC00_0100);
    assert_eq!(reserved.inst_name(), InstName::Und);

    // End-to-end through the decode table: a SIMD `LDR S0, #imm` (opc=00) decodes
    // to `Ldr_Literal`, and the full decode returns the SimdMemLit variant.
    let table = OpCodeTable::new_a64();
    let decoded = table.decode(0x1000, 0x1C00_0100); // opc=00 -> S register
    assert_eq!(decoded.inst_name(), InstName::Ldr_Literal);
    assert!(matches!(decoded, OpCode::SimdMemLit(_)));
}
