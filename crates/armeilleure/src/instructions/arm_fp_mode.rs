// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! Host FP-mode (MXCSR) synchronization with the guest FPCR.
//!
//! The SSE/AVX intrinsic FP fast paths round and flush denormals according to
//! the *host* MXCSR, not the guest FPCR. When the guest selects a non-default
//! rounding mode or flush-to-zero, those paths would compute with the wrong
//! mode unless the host MXCSR is kept in sync.
//!
//! C# does so with `InstEmitSimdHelper.EnterArmFpMode` / `ExitArmFpMode`, which
//! bracket every function that contains floating-point arithmetic and every call it
//! makes. Here the mode changes where guest and host code meet instead, so that guest
//! code can call guest code without a look at the FPCR:
//!
//! - While generated code runs, MXCSR is in the mode that the FPCR in the native
//!   context selects. The host enters it on the way into a function
//!   ([`host_entry`](crate::codegen::host_entry)), and generated code follows each
//!   `MSR FPCR` with [`emit_update_arm_fp_mode`].
//! - While host code runs, MXCSR is in the host default mode (round-to-nearest, no
//!   flush-to-zero). The host gets it back when the function returns, and every part
//!   of the runtime that generated code calls into holds a [`HostFpMode`] meanwhile.
//!   Helpers that stand in for guest instructions are the exception, as they have to
//!   compute what the guest would.
//!
//! # Register barriers in the code generator
//!
//! Cranelift models FP arithmetic as pure, so only data dependencies keep an
//! `fadd` on the right side of an MXCSR change. Hence all guest registers are flushed
//! before the one that [`emit_update_arm_fp_mode`] makes and reloaded after it (see
//! `host_call_effect` in `cranelift_lowering`), and likewise around a guest call, as
//! the callee may make one. A call into the runtime needs no barrier for this, because
//! it returns in the mode it was made in.

use std::marker::PhantomData;

use crate::decoders::{InstName, OpCode};
#[cfg(target_arch = "x86_64")]
use crate::intermediate_repr::OperandType;
#[cfg(target_arch = "x86_64")]
use crate::intermediate_repr::{Register, RegisterType};
#[cfg(target_arch = "x86_64")]
use crate::state::{FpState, NativeContext};
use crate::translation::ArmEmitterContext;

// MXCSR control bits (Intel SDM; matches C# `CodeGen.X86.Mxcsr`).
#[cfg(target_arch = "x86_64")]
mod mxcsr {
    pub const FTZ: i32 = 1 << 15; // Flush To Zero
    pub const RHI: i32 = 1 << 14; // Rounding-mode high bit
    pub const RLO: i32 = 1 << 13; // Rounding-mode low bit
    pub const UM: i32 = 1 << 11; // Underflow Mask
    pub const DM: i32 = 1 << 8; // Denormal Mask
    pub const DAZ: i32 = 1 << 6; // Denormals Are Zero
    /// Bits this sync owns: rounding mode + flush-to-zero / denormals-are-zero.
    pub const MODE_MASK: i32 = FTZ | DAZ | RHI | RLO;
}

/// `stmxcsr` -- read the host MXCSR control/status word.
#[cfg(target_arch = "x86_64")]
#[must_use]
pub extern "C" fn host_get_mxcsr() -> u32 {
    let mut value: u32 = 0;
    // SAFETY: `stmxcsr` writes the 4-byte MXCSR image to the given address; we
    // pass a pointer to a live, suitably-sized local. It touches no other state.
    unsafe {
        core::arch::asm!(
            "stmxcsr [{p}]",
            p = in(reg) core::ptr::addr_of_mut!(value),
            options(nostack, preserves_flags),
        );
    }
    value
}

/// `ldmxcsr` -- load the host MXCSR control/status word.
#[cfg(target_arch = "x86_64")]
pub extern "C" fn host_set_mxcsr(value: u32) {
    // SAFETY: `ldmxcsr` reads the 4-byte MXCSR image from the given address; we
    // pass a pointer to a live local holding the desired control word.
    unsafe {
        core::arch::asm!(
            "ldmxcsr [{p}]",
            p = in(reg) core::ptr::addr_of!(value),
            options(nostack, preserves_flags),
        );
    }
}

/// `ldmxcsr` -- apply guest ARM FP rounding / flush-to-zero bits (`mode_bits`)
/// to the host MXCSR in a single helper call.
#[cfg(target_arch = "x86_64")]
pub extern "C" fn host_set_arm_fp_mode(mode_bits: u32) {
    let cur = host_get_mxcsr();
    #[allow(clippy::cast_sign_loss)]
    let next = (cur & !(mxcsr::MODE_MASK as u32)) | mode_bits;
    host_set_mxcsr(next);
}

/// Enter the guest FP mode from the host default one: read the FPCR rounding /
/// flush-to-zero flags from the native context and, if they select another mode,
/// apply them to the host MXCSR.
///
/// # Safety
///
/// `ctx_base` must be the base pointer of a live [`NativeContext`].
#[cfg(target_arch = "x86_64")]
pub unsafe fn host_enter_arm_fp_mode(ctx_base: *const u8) {
    let is_set = |state: FpState| {
        let flag = Register::new(state as i32, RegisterType::FpFlag);
        let offset = NativeContext::get_register_offset(flag);
        // The context storage is `repr(C)` with naturally-aligned `u32` flags.
        #[allow(clippy::cast_ptr_alignment)]
        // SAFETY: per the contract above, `ctx_base` is the live context base.
        let value = unsafe { ctx_base.add(offset).cast::<u32>().read() };
        value != 0
    };

    let mut mode_bits = 0;
    if is_set(FpState::FzFlag) {
        mode_bits |= mxcsr::FTZ | mxcsr::DAZ | mxcsr::UM | mxcsr::DM;
    }
    // The bit order is reversed; see `emit_compute_mxcsr_mode_bits`.
    if is_set(FpState::RMode0Flag) {
        mode_bits |= mxcsr::RHI;
    }
    if is_set(FpState::RMode1Flag) {
        mode_bits |= mxcsr::RLO;
    }
    if mode_bits != 0 {
        host_set_arm_fp_mode(mode_bits as u32);
    }
}

/// Restore the host default FP mode (round-to-nearest, no flush-to-zero), and return
/// the MXCSR it replaces, if it was not in effect.
#[cfg(target_arch = "x86_64")]
pub fn host_reset_arm_fp_mode() -> Option<u32> {
    let cur = host_get_mxcsr();
    #[allow(clippy::cast_sign_loss)]
    let next = cur & !(mxcsr::MODE_MASK as u32);
    (next != cur).then(|| {
        host_set_mxcsr(next);
        cur
    })
}

/// Keeps the thread in the host default FP mode until dropped, and then returns to the
/// mode it was in before.
///
/// Whatever generated code calls must hold one while it runs host code that is not
/// part of emulating an instruction (see the module docs).
#[must_use]
pub struct HostFpMode {
    /// The MXCSR to return to, if it is in another mode.
    #[cfg(target_arch = "x86_64")]
    guest_mxcsr: Option<u32>,
    /// MXCSR belongs to the thread, so the guard must stay on it.
    _not_send: PhantomData<*const ()>,
}

impl HostFpMode {
    /// Switch to the host default FP mode.
    #[cfg_attr(not(target_arch = "x86_64"), allow(clippy::missing_const_for_fn))]
    pub fn enter() -> Self {
        Self {
            #[cfg(target_arch = "x86_64")]
            guest_mxcsr: host_reset_arm_fp_mode(),
            _not_send: PhantomData,
        }
    }
}

#[cfg(target_arch = "x86_64")]
impl Drop for HostFpMode {
    fn drop(&mut self) {
        if let Some(mxcsr) = self.guest_mxcsr {
            host_set_mxcsr(mxcsr);
        }
    }
}

/// Whether a decoded A64 opcode performs floating-point arithmetic whose result
/// depends on the host FP rounding / flush-to-zero mode.
///
/// The translator no longer asks: all guest code runs in the guest FP mode.
///
/// Conservative: it includes every SIMD/FP *compute* form (so it can never miss
/// a rounding op) except the instructions `is_fp_mode_independent` names one
/// by one. The pure data-movement and memory forms (INS/DUP/EXT/TBL and all SIMD
/// loads/stores) have opcode classes of their own and never round either.
#[allow(dead_code)]
#[must_use]
pub const fn opcode_uses_host_fp_mode(op: &OpCode) -> bool {
    matches!(
        op,
        OpCode::Simd(_)
            | OpCode::SimdCvt(_)
            | OpCode::SimdFcond(_)
            | OpCode::SimdReg(_)
            | OpCode::SimdRegElem(_)
            | OpCode::SimdRegElemF(_)
            | OpCode::SimdShImm(_)
    ) && !is_fp_mode_independent(op.inst_name())
}

/// Whether a SIMD instruction's emitter uses only integer, bitwise, or
/// bit-copying host operations, whose results never depend on MXCSR.
///
/// This is an allowlist: an instruction that is not named here counts as dependent.
/// Naming one means its emitter must stay free of FP arithmetic, compares, and
/// conversions.
const fn is_fp_mode_independent(name: InstName) -> bool {
    use InstName as N;

    // Three-register integer, logical, permute, and crypto forms.
    let three_register = matches!(
        name,
        N::Add_S
            | N::Add_V
            | N::Addhn_V
            | N::Addp_V
            | N::And_V
            | N::Bic_V
            | N::Bif_V
            | N::Bit_V
            | N::Bsl_V
            | N::Cmeq_S
            | N::Cmeq_V
            | N::Cmge_S
            | N::Cmge_V
            | N::Cmgt_S
            | N::Cmgt_V
            | N::Cmhi_S
            | N::Cmhi_V
            | N::Cmhs_S
            | N::Cmhs_V
            | N::Cmtst_S
            | N::Cmtst_V
            | N::Eor_V
            | N::Mla_V
            | N::Mls_V
            | N::Mul_V
            | N::Orn_V
            | N::Orr_V
            | N::Pmul_V
            | N::Pmull_V
            | N::Raddhn_V
            | N::Rsubhn_V
            | N::Saba_V
            | N::Sabal_V
            | N::Sabd_V
            | N::Sabdl_V
            | N::Saddl_V
            | N::Saddw_V
            | N::Sdot_V
            | N::Sha1c_V
            | N::Sha1m_V
            | N::Sha1p_V
            | N::Sha1su0_V
            | N::Sha256h2_V
            | N::Sha256h_V
            | N::Sha256su1_V
            | N::Shadd_V
            | N::Shsub_V
            | N::Smax_V
            | N::Smaxp_V
            | N::Smin_V
            | N::Sminp_V
            | N::Smlal_V
            | N::Smlsl_V
            | N::Smull_V
            | N::Sqadd_S
            | N::Sqadd_V
            | N::Sqdmlal_S
            | N::Sqdmlal_V
            | N::Sqdmlsl_S
            | N::Sqdmlsl_V
            | N::Sqdmulh_S
            | N::Sqdmulh_V
            | N::Sqdmull_S
            | N::Sqdmull_V
            | N::Sqrdmlah_S
            | N::Sqrdmlah_V
            | N::Sqrdmlsh_S
            | N::Sqrdmlsh_V
            | N::Sqrdmulh_S
            | N::Sqrdmulh_V
            | N::Sqrshl_S
            | N::Sqrshl_V
            | N::Sqshl_S
            | N::Sqshl_V
            | N::Sqsub_S
            | N::Sqsub_V
            | N::Srhadd_V
            | N::Srshl_S
            | N::Srshl_V
            | N::Sshl_S
            | N::Sshl_V
            | N::Ssubl_V
            | N::Ssubw_V
            | N::Sub_S
            | N::Sub_V
            | N::Subhn_V
            | N::Trn1_V
            | N::Trn2_V
            | N::Uaba_V
            | N::Uabal_V
            | N::Uabd_V
            | N::Uabdl_V
            | N::Uaddl_V
            | N::Uaddw_V
            | N::Udot_V
            | N::Uhadd_V
            | N::Uhsub_V
            | N::Umax_V
            | N::Umaxp_V
            | N::Umin_V
            | N::Uminp_V
            | N::Umlal_V
            | N::Umlsl_V
            | N::Umull_V
            | N::Uqadd_S
            | N::Uqadd_V
            | N::Uqrshl_S
            | N::Uqrshl_V
            | N::Uqshl_S
            | N::Uqshl_V
            | N::Uqsub_S
            | N::Uqsub_V
            | N::Urhadd_V
            | N::Urshl_S
            | N::Urshl_V
            | N::Ushl_S
            | N::Ushl_V
            | N::Usubl_V
            | N::Usubw_V
            | N::Uzp1_V
            | N::Uzp2_V
            | N::Zip1_V
            | N::Zip2_V
    );
    // Integer by-element forms.
    let by_element = matches!(
        name,
        N::Mla_Ve
            | N::Mls_Ve
            | N::Mul_Ve
            | N::Sdot_Ve
            | N::Smlal_Ve
            | N::Smlsl_Ve
            | N::Smull_Ve
            | N::Sqdmlal_Se
            | N::Sqdmlal_Ve
            | N::Sqdmlsl_Se
            | N::Sqdmlsl_Ve
            | N::Sqdmulh_Se
            | N::Sqdmulh_Ve
            | N::Sqdmull_Se
            | N::Sqdmull_Ve
            | N::Sqrdmlah_Se
            | N::Sqrdmlah_Ve
            | N::Sqrdmlsh_Se
            | N::Sqrdmlsh_Ve
            | N::Sqrdmulh_Se
            | N::Sqrdmulh_Ve
            | N::Udot_Ve
            | N::Umlal_Ve
            | N::Umlsl_Ve
            | N::Umull_Ve
    );
    // Two-register integer, reduction, narrowing, and crypto forms.
    let two_register = matches!(
        name,
        N::Abs_S
            | N::Abs_V
            | N::Addp_S
            | N::Addv_V
            | N::Aesd_V
            | N::Aese_V
            | N::Aesimc_V
            | N::Aesmc_V
            | N::Cls_V
            | N::Clz_V
            | N::Cmle_S
            | N::Cmle_V
            | N::Cmlt_S
            | N::Cmlt_V
            | N::Cnt_V
            | N::Neg_S
            | N::Neg_V
            | N::Not_V
            | N::Rbit_V
            | N::Rev16_V
            | N::Rev32_V
            | N::Rev64_V
            | N::Sadalp_V
            | N::Saddlp_V
            | N::Saddlv_V
            | N::Sha1h_V
            | N::Sha1su1_V
            | N::Sha256su0_V
            | N::Shll_V
            | N::Smaxv_V
            | N::Sminv_V
            | N::Sqabs_S
            | N::Sqabs_V
            | N::Sqneg_S
            | N::Sqneg_V
            | N::Sqxtn_S
            | N::Sqxtn_V
            | N::Sqxtun_S
            | N::Sqxtun_V
            | N::Suqadd_S
            | N::Suqadd_V
            | N::Uadalp_V
            | N::Uaddlp_V
            | N::Uaddlv_V
            | N::Umaxv_V
            | N::Uminv_V
            | N::Uqxtn_S
            | N::Uqxtn_V
            | N::Urecpe_V
            | N::Ursqrte_V
            | N::Usqadd_S
            | N::Usqadd_V
            | N::Xtn_V
    );
    // Integer shift-by-immediate forms.
    let shift_immediate = matches!(
        name,
        N::Rshrn_V
            | N::Shl_S
            | N::Shl_V
            | N::Shrn_V
            | N::Sli_S
            | N::Sli_V
            | N::Sqrshrn_S
            | N::Sqrshrn_V
            | N::Sqrshrun_S
            | N::Sqrshrun_V
            | N::Sqshl_Si
            | N::Sqshl_Vi
            | N::Sqshlu_Si
            | N::Sqshlu_Vi
            | N::Sqshrn_S
            | N::Sqshrn_V
            | N::Sqshrun_S
            | N::Sqshrun_V
            | N::Sri_S
            | N::Sri_V
            | N::Srshr_S
            | N::Srshr_V
            | N::Srsra_S
            | N::Srsra_V
            | N::Sshll_V
            | N::Sshr_S
            | N::Sshr_V
            | N::Ssra_S
            | N::Ssra_V
            | N::Uqrshrn_S
            | N::Uqrshrn_V
            | N::Uqshl_Si
            | N::Uqshl_Vi
            | N::Uqshrn_S
            | N::Uqshrn_V
            | N::Urshr_S
            | N::Urshr_V
            | N::Ursra_S
            | N::Ursra_V
            | N::Ushll_V
            | N::Ushr_S
            | N::Ushr_V
            | N::Usra_S
            | N::Usra_V
    );
    // FP moves, selects, and sign-bit edits: bit copies that never round.
    let fp_bit_copy = matches!(
        name,
        N::Fabs_S
            | N::Fabs_V
            | N::Fcsel_S
            | N::Fmov_Ftoi
            | N::Fmov_Ftoi1
            | N::Fmov_Itof
            | N::Fmov_Itof1
            | N::Fmov_S
            | N::Fneg_S
            | N::Fneg_V
    );

    three_register || by_element || two_register || shift_immediate || fp_bit_copy
}

/// Compute the x86 MXCSR mode bits from the guest `FPCR` `(fz, r0, r1)` flags.
#[cfg(target_arch = "x86_64")]
fn emit_compute_mxcsr_mode_bits(
    ctx: &mut ArmEmitterContext,
    fz: crate::intermediate_repr::OperandId,
    r0: crate::intermediate_repr::OperandId,
    r1: crate::intermediate_repr::OperandId,
) -> crate::intermediate_repr::OperandId {
    let zero = ctx.ctx.const_i32(0);
    // Flush-to-zero maps to FTZ + DAZ, and (per the SSE model) also masks the
    // underflow and denormal exceptions so they do not fire.
    let fz_bits = ctx
        .ctx
        .const_i32(mxcsr::FTZ | mxcsr::DAZ | mxcsr::UM | mxcsr::DM);
    let fz_sel = ctx.ctx.conditional_select(fz, fz_bits, zero);

    // X86 round modes:  nearest, negative, positive, zero
    // ARM round modes:  nearest, positive, negative, zero
    // The bit order is reversed, so RMode bit 0 -> Rhi and RMode bit 1 -> Rlo.
    let rhi = ctx.ctx.const_i32(mxcsr::RHI);
    let r0_sel = ctx.ctx.conditional_select(r0, rhi, zero);
    let bits = ctx.ctx.bitwise_or(fz_sel, r0_sel);

    let rlo = ctx.ctx.const_i32(mxcsr::RLO);
    let r1_sel = ctx.ctx.conditional_select(r1, rlo, zero);
    ctx.ctx.bitwise_or(bits, r1_sel)
}

/// Re-sync the host MXCSR after a guest `MSR FPCR` / `VMSR FPSCR`. Every write of the
/// FPCR must be followed by this, as the code that depends on it may be in another
/// function. No-op on non-x86.
pub fn emit_update_arm_fp_mode(ctx: &mut ArmEmitterContext) {
    #[cfg(target_arch = "x86_64")]
    {
        use super::inst_emit_helper::get_fp_flag;
        use super::inst_emit_simd_helper::emit_native_call;

        let fz = get_fp_flag(ctx, FpState::FzFlag);
        let r0 = get_fp_flag(ctx, FpState::RMode0Flag);
        let r1 = get_fp_flag(ctx, FpState::RMode1Flag);
        let mode_bits = emit_compute_mxcsr_mode_bits(ctx, fz, r0, r1);
        emit_native_call(
            ctx,
            host_set_arm_fp_mode as *const (),
            OperandType::None,
            &[mode_bits],
        );
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        let _ = ctx;
    }
}
