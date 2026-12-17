// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! Host FP-mode (MXCSR) synchronization with the guest FPCR.
//!
//! The SSE/AVX intrinsic FP fast paths round and flush denormals according to
//! the *host* MXCSR, not the guest FPCR. When the guest selects a non-default
//! rounding mode or flush-to-zero, those paths would compute with the wrong
//! mode unless the host MXCSR is kept in sync.
//!
//! This mirrors C# `InstEmitSimdHelper.EnterArmFpMode` / `ExitArmFpMode`: a
//! translated block that contains floating-point arithmetic brackets its body,
//! setting the host MXCSR from the guest FPCR on entry (and again after any
//! `MSR FPCR`), and restoring the host default (round-to-nearest, no
//! flush-to-zero) before it returns to the host dispatcher. Pure-integer blocks
//! are left untouched, so integer-only hot paths pay nothing.
//!
//! Because each translated block returns to the (Rust) dispatch loop, entering
//! the guest FP mode at every FP block's prologue is what picks up an `MSR FPCR`
//! performed by an *earlier* block; the inline [`emit_update_arm_fp_mode`] after
//! `MSR FPCR` covers a change made within the *same* block.

use crate::decoders::OpCode;
use crate::intermediate_repr::OperandType;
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

/// `ldmxcsr` -- restore the host default FP mode (round-to-nearest, no
/// flush-to-zero) in a single helper call.
#[cfg(target_arch = "x86_64")]
pub extern "C" fn host_reset_arm_fp_mode() {
    let cur = host_get_mxcsr();
    #[allow(clippy::cast_sign_loss)]
    let next = cur & !(mxcsr::MODE_MASK as u32);
    host_set_mxcsr(next);
}

/// Whether a decoded A64 opcode performs floating-point arithmetic whose result
/// depends on the host FP rounding / flush-to-zero mode -- i.e. whether a block
/// containing it must bracket its body with the guest FP mode.
///
/// Conservative: it includes every SIMD/FP *compute* form (so it can never miss
/// a rounding op) but excludes the pure data-movement and memory forms (FMOV,
/// INS/DUP/EXT/TBL, and all SIMD loads/stores), which never round -- so
/// NEON-based `memcpy`/shuffle blocks stay unbracketed. Integer vector ALU ops
/// share these forms and are harmlessly over-bracketed.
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
    )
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

/// Emit code to set the host MXCSR rounding / flush-to-zero from the guest FPCR
/// (the prologue of an FP block). Fast-paths the default IEEE-754 guest FPCR
/// (`fz == 0 && rmode == 0`) with zero helper calls or register spills.
/// No-op on non-x86.
pub fn emit_enter_arm_fp_mode(ctx: &mut ArmEmitterContext) {
    #[cfg(target_arch = "x86_64")]
    {
        use super::inst_emit_helper::get_fp_flag;
        use super::inst_emit_simd_helper::emit_native_call;
        use crate::intermediate_repr::BasicBlockFrequency;
        use crate::state::FpState;

        let fz = get_fp_flag(ctx, FpState::FzFlag);
        let r0 = get_fp_flag(ctx, FpState::RMode0Flag);
        let r1 = get_fp_flag(ctx, FpState::RMode1Flag);

        // When guest FPCR is in default mode (RN, no FTZ), it matches the host
        // default MXCSR, so skip the helper call completely on the hot path.
        let non_default = ctx.ctx.bitwise_or(fz, r0);
        let non_default = ctx.ctx.bitwise_or(non_default, r1);
        let lbl_done = ctx.ctx.label();
        ctx.ctx
            .branch_if_false(lbl_done, non_default, BasicBlockFrequency::Default);

        let mode_bits = emit_compute_mxcsr_mode_bits(ctx, fz, r0, r1);
        emit_native_call(
            ctx,
            host_set_arm_fp_mode as *const (),
            OperandType::None,
            &[mode_bits],
        );

        ctx.ctx.mark_label(lbl_done, BasicBlockFrequency::Default);
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        let _ = ctx;
    }
}

/// Re-sync the host MXCSR unconditionally after a guest `MSR FPCR` / `VMSR FPSCR`
/// within an FP block (including transitions back to default IEEE-754 mode).
pub fn emit_update_arm_fp_mode(ctx: &mut ArmEmitterContext) {
    #[cfg(target_arch = "x86_64")]
    {
        use super::inst_emit_helper::get_fp_flag;
        use super::inst_emit_simd_helper::emit_native_call;
        use crate::state::FpState;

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

/// Emit code to restore the host default FP mode (round-to-nearest, no
/// flush-to-zero) before returning to the host or invoking a chained callee.
/// Skips the helper call completely when guest FPCR is already in default mode.
/// No-op on non-x86.
pub fn emit_exit_arm_fp_mode(ctx: &mut ArmEmitterContext) {
    #[cfg(target_arch = "x86_64")]
    {
        use super::inst_emit_helper::get_fp_flag;
        use super::inst_emit_simd_helper::emit_native_call;
        use crate::intermediate_repr::BasicBlockFrequency;
        use crate::state::FpState;

        let fz = get_fp_flag(ctx, FpState::FzFlag);
        let r0 = get_fp_flag(ctx, FpState::RMode0Flag);
        let r1 = get_fp_flag(ctx, FpState::RMode1Flag);
        let non_default = ctx.ctx.bitwise_or(fz, r0);
        let non_default = ctx.ctx.bitwise_or(non_default, r1);
        let lbl_done = ctx.ctx.label();
        ctx.ctx
            .branch_if_false(lbl_done, non_default, BasicBlockFrequency::Default);

        emit_native_call(
            ctx,
            host_reset_arm_fp_mode as *const (),
            OperandType::None,
            &[],
        );

        ctx.ctx.mark_label(lbl_done, BasicBlockFrequency::Default);
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        let _ = ctx;
    }
}
