// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! Tests for state types.

use super::*;

#[test]
fn pstate_flag_values() {
    assert_eq!(PState::TFlag as u8, 5);
    assert_eq!(PState::EFlag as u8, 9);
    assert_eq!(PState::Ge0Flag as u8, 16);
    assert_eq!(PState::Ge3Flag as u8, 19);
    assert_eq!(PState::QFlag as u8, 27);
    assert_eq!(PState::VFlag as u8, 28);
    assert_eq!(PState::CFlag as u8, 29);
    assert_eq!(PState::ZFlag as u8, 30);
    assert_eq!(PState::NFlag as u8, 31);
}

#[test]
fn pstate_ordering() {
    // VFlag < CFlag < ZFlag < NFlag for comparison fusion.
    assert!(PState::VFlag < PState::CFlag);
    assert!(PState::CFlag < PState::ZFlag);
    assert!(PState::ZFlag < PState::NFlag);
}

#[test]
fn fp_state_fpsr_bits() {
    assert_eq!(FpState::IocFlag as u8, 0);
    assert_eq!(FpState::DzcFlag as u8, 1);
    assert_eq!(FpState::OfcFlag as u8, 2);
    assert_eq!(FpState::UfcFlag as u8, 3);
    assert_eq!(FpState::IxcFlag as u8, 4);
    assert_eq!(FpState::IdcFlag as u8, 7);
    assert_eq!(FpState::QcFlag as u8, 27);
}

#[test]
fn fp_state_fpcr_bits() {
    assert_eq!(FpState::IoeFlag as u8, 8);
    assert_eq!(FpState::DzeFlag as u8, 9);
    assert_eq!(FpState::FzFlag as u8, 24);
    assert_eq!(FpState::DnFlag as u8, 25);
    assert_eq!(FpState::AhpFlag as u8, 26);
}

#[test]
fn fpsr_mask_value() {
    assert_eq!(Fpsr::MASK.bits(), 0x0800_009F);
}

#[test]
fn fpcr_mask_value() {
    assert_eq!(Fpcr::MASK.bits(), 0x07C0_9F00);
}

#[test]
fn fpscr_mask_value() {
    assert_eq!(Fpscr::MASK.bits(), 0xFFC0_9F9F);
}

#[test]
fn fpscr_nzcv_bits() {
    assert_eq!(Fpscr::N.bits(), 1 << 31);
    assert_eq!(Fpscr::Z.bits(), 1 << 30);
    assert_eq!(Fpscr::C.bits(), 1 << 29);
    assert_eq!(Fpscr::V.bits(), 1 << 28);
}

#[test]
fn fp_rounding_mode_values() {
    assert_eq!(FpRoundingMode::ToNearest as u8, 0);
    assert_eq!(FpRoundingMode::TowardsPlusInfinity as u8, 1);
    assert_eq!(FpRoundingMode::TowardsMinusInfinity as u8, 2);
    assert_eq!(FpRoundingMode::TowardsZero as u8, 3);
    assert_eq!(FpRoundingMode::ToNearestAway as u8, 4);
}

#[test]
fn fp_exception_values() {
    assert_eq!(FpException::InvalidOp as u8, 0);
    assert_eq!(FpException::DivideByZero as u8, 1);
    assert_eq!(FpException::Overflow as u8, 2);
    assert_eq!(FpException::Underflow as u8, 3);
    assert_eq!(FpException::Inexact as u8, 4);
    assert_eq!(FpException::InputDenorm as u8, 7);
}

#[test]
fn fp_type_variants() {
    // Ensure all variants are distinct.
    let variants = [
        FpType::Nonzero,
        FpType::Zero,
        FpType::Infinity,
        FpType::QNaN,
        FpType::SNaN,
    ];
    for (i, a) in variants.iter().enumerate() {
        for (j, b) in variants.iter().enumerate() {
            assert_eq!(i == j, a == b);
        }
    }
}

#[test]
fn execution_mode_values() {
    assert_eq!(ExecutionMode::Aarch32Arm as u8, 0);
    assert_eq!(ExecutionMode::Aarch32Thumb as u8, 1);
    assert_eq!(ExecutionMode::Aarch64 as u8, 2);
}

#[test]
fn aarch32_mode_values() {
    assert_eq!(Aarch32Mode::User as u8, 0x10);
    assert_eq!(Aarch32Mode::Fiq as u8, 0x11);
    assert_eq!(Aarch32Mode::Irq as u8, 0x12);
    assert_eq!(Aarch32Mode::Supervisor as u8, 0x13);
    assert_eq!(Aarch32Mode::Monitor as u8, 0x16);
    assert_eq!(Aarch32Mode::Abort as u8, 0x17);
    assert_eq!(Aarch32Mode::Hypervisor as u8, 0x1A);
    assert_eq!(Aarch32Mode::Undefined as u8, 0x1B);
    assert_eq!(Aarch32Mode::System as u8, 0x1F);
}

#[test]
fn register_alias_aarch32() {
    assert_eq!(RegisterAlias::AARCH32_SP, 13);
    assert_eq!(RegisterAlias::AARCH32_LR, 14);
    assert_eq!(RegisterAlias::AARCH32_PC, 15);
}

#[test]
fn register_alias_aarch64() {
    assert_eq!(RegisterAlias::LR, 30);
    assert_eq!(RegisterAlias::ZR, 31);
}

#[test]
fn register_alias_banked_user() {
    assert_eq!(RegisterAlias::R8_USR, 8);
    assert_eq!(RegisterAlias::SP_USR, 13);
    assert_eq!(RegisterAlias::LR_USR, 14);
}

#[test]
fn register_alias_banked_fiq() {
    assert_eq!(RegisterAlias::R8_FIQ, 24);
    assert_eq!(RegisterAlias::R12_FIQ, 28);
    assert_eq!(RegisterAlias::SP_FIQ, 29);
    assert_eq!(RegisterAlias::LR_FIQ, 30);
}

#[test]
fn register_consts_layout() {
    assert_eq!(RegisterConsts::INT_REGS_COUNT, 32);
    assert_eq!(RegisterConsts::VEC_REGS_COUNT, 32);
    assert_eq!(RegisterConsts::FLAGS_COUNT, 32);
    assert_eq!(RegisterConsts::FP_FLAGS_COUNT, 32);
    assert_eq!(RegisterConsts::INT_AND_VEC_REGS_COUNT, 64);
    assert_eq!(RegisterConsts::FP_FLAGS_OFFSET, 96);
    assert_eq!(RegisterConsts::TOTAL_COUNT, 128);
    assert_eq!(RegisterConsts::ZERO_INDEX, 31);
}

// -- NativeContext tests --

#[test]
fn native_context_default_init() {
    let ctx = NativeContext::new();
    for i in 0..32 {
        assert_eq!(ctx.get_x(i), 0, "x{i} should be 0");
    }
    for i in 0..32 {
        assert_eq!(ctx.get_v(i), V128::ZERO, "v{i} should be zero");
    }
    assert!(!ctx.get_pstate_flag(PState::NFlag));
    assert!(!ctx.get_pstate_flag(PState::ZFlag));
    // A fresh context is runnable with a full synchronization budget (C#
    // `ExecutionContext` ctor: `Running = true` + `SetCounter(MinCountForCheck)`).
    assert!(ctx.get_running());
    assert_eq!(ctx.get_counter(), NativeContext::MIN_COUNT_FOR_CHECK);
    ctx.stop_running();
    assert!(!ctx.get_running(), "stop_running clears the running flag");
    assert_eq!(ctx.get_counter(), 0, "stop_running zeroes the counter");
}

#[test]
fn native_context_int_registers() {
    let ctx = NativeContext::new();
    ctx.set_x(0, 0xDEAD_BEEF);
    ctx.set_x(31, 0xCAFE_BABE);
    assert_eq!(ctx.get_x(0), 0xDEAD_BEEF);
    assert_eq!(ctx.get_x(31), 0xCAFE_BABE);
    ctx.set_x(0, 42);
    assert_eq!(ctx.get_x(0), 42);
}

#[test]
fn native_context_vec_registers() {
    let ctx = NativeContext::new();
    let val = V128::from_u64(0x1111_2222_3333_4444, 0x5555_6666_7777_8888);
    ctx.set_v(0, val);
    ctx.set_v(31, V128::from_u64(1, 2));
    assert_eq!(ctx.get_v(0), val);
    assert_eq!(ctx.get_v(31), V128::from_u64(1, 2));
}

#[test]
fn native_context_pstate_flags() {
    let ctx = NativeContext::new();
    ctx.set_pstate_flag(PState::NFlag, true);
    ctx.set_pstate_flag(PState::ZFlag, true);
    assert!(ctx.get_pstate_flag(PState::NFlag));
    assert!(ctx.get_pstate_flag(PState::ZFlag));
    assert!(!ctx.get_pstate_flag(PState::CFlag));
    let ps = ctx.get_pstate();
    assert_ne!(ps & (1 << 31), 0);
    assert_ne!(ps & (1 << 30), 0);
    assert_eq!(ps & (1 << 29), 0);
}

#[test]
fn native_context_composite_pstate() {
    let ctx = NativeContext::new();
    let value = (1u32 << 31) | (1u32 << 29);
    ctx.set_pstate(value);
    assert!(ctx.get_pstate_flag(PState::NFlag));
    assert!(ctx.get_pstate_flag(PState::CFlag));
    assert!(!ctx.get_pstate_flag(PState::ZFlag));
    assert_eq!(ctx.get_pstate(), value);
}

#[test]
fn native_context_fp_state() {
    let ctx = NativeContext::new();
    ctx.set_fp_state_flag(FpState::IocFlag, true);
    assert!(ctx.get_fp_state_flag(FpState::IocFlag));
    assert!(!ctx.get_fp_state_flag(FpState::DzcFlag));
    let fp = ctx.get_fp_state(u32::MAX);
    assert_ne!(fp & 1, 0);
}

#[test]
fn native_context_tpidr() {
    let ctx = NativeContext::new();
    ctx.set_tpidr_el0(0x1234);
    ctx.set_tpidr_ro_el0(0x5678);
    ctx.set_tpidr2_el0(-1);
    assert_eq!(ctx.get_tpidr_el0(), 0x1234);
    assert_eq!(ctx.get_tpidr_ro_el0(), 0x5678);
    assert_eq!(ctx.get_tpidr2_el0(), -1);
}

#[test]
fn native_context_running_and_counter() {
    let ctx = NativeContext::new();
    ctx.set_running(true);
    assert!(ctx.get_running());
    ctx.set_counter(4000);
    assert_eq!(ctx.get_counter(), 4000);
    ctx.set_running(false);
    assert!(!ctx.get_running());
}

#[test]
fn native_context_register_offsets() {
    use crate::intermediate_repr::{Register, RegisterType};

    let off = NativeContext::get_register_offset(Register::new(0, RegisterType::Integer));
    assert_eq!(off, 0);
    let off = NativeContext::get_register_offset(Register::new(1, RegisterType::Integer));
    assert_eq!(off, 8);

    let vec_off = NativeContext::get_register_offset(Register::new(0, RegisterType::Vector));
    assert_eq!(vec_off, 32 * 8);
    let vec1_off = NativeContext::get_register_offset(Register::new(1, RegisterType::Vector));
    assert_eq!(vec1_off, 32 * 8 + 16);

    let flag_off = NativeContext::get_register_offset(Register::new(0, RegisterType::Flag));
    assert_eq!(flag_off, 32 * 8 + 32 * 16);

    let fpflag_off = NativeContext::get_register_offset(Register::new(0, RegisterType::FpFlag));
    assert_eq!(fpflag_off, 32 * 8 + 32 * 16 + 32 * 4);
}

#[test]
fn native_context_named_offsets() {
    let tpidr = NativeContext::tpidr_el0_offset();
    let tpidr_ro = NativeContext::tpidr_ro_el0_offset();
    let counter = NativeContext::counter_offset();
    let dispatch = NativeContext::dispatch_address_offset();
    let exclusive = NativeContext::exclusive_address_offset();
    let running = NativeContext::running_offset();
    let call_depth = NativeContext::call_depth_offset();
    let debug_pc = NativeContext::debug_precise_pc_offset();

    let fp_flags_end = 32 * 8 + 32 * 16 + 32 * 4 + 32 * 4;
    assert!(tpidr >= fp_flags_end);
    assert!(tpidr_ro > tpidr);
    assert!(counter > tpidr_ro);
    assert!(dispatch > counter);
    assert!(exclusive > dispatch);
    assert!(running > exclusive);
    assert!(call_depth > running);
    assert!(debug_pc > call_depth);
}

#[test]
fn native_context_base_ptr_not_null() {
    let ctx = NativeContext::new();
    assert!(!ctx.base_ptr().is_null());
}
