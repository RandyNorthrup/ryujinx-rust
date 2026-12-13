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

/// Emit code to set the host MXCSR rounding / flush-to-zero from the guest FPCR
/// (the prologue of an FP block, and the `MSR FPCR` re-sync). No-op on non-x86.
pub fn emit_enter_arm_fp_mode(ctx: &mut ArmEmitterContext) {
    #[cfg(target_arch = "x86_64")]
    {
        use super::inst_emit_helper::get_fp_flag;
        use super::inst_emit_simd_helper::emit_native_call;
        use crate::state::FpState;

        // mxcsr = host_get_mxcsr()
        let mxcsr = emit_native_call(ctx, host_get_mxcsr as *const (), OperandType::I32, &[]);

        let fz = get_fp_flag(ctx, FpState::FzFlag);
        let r0 = get_fp_flag(ctx, FpState::RMode0Flag);
        let r1 = get_fp_flag(ctx, FpState::RMode1Flag);

        // Clear the bits this sync owns, then OR in the guest's selection.
        let clear = ctx.ctx.const_i32(!mxcsr::MODE_MASK);
        let mxcsr = ctx.ctx.bitwise_and(mxcsr, clear);

        // Flush-to-zero maps to FTZ + DAZ, and (per the SSE model) also masks the
        // underflow and denormal exceptions so they do not fire.
        let zero = ctx.ctx.const_i32(0);
        let fz_bits = ctx
            .ctx
            .const_i32(mxcsr::FTZ | mxcsr::DAZ | mxcsr::UM | mxcsr::DM);
        let fz_sel = ctx.ctx.conditional_select(fz, fz_bits, zero);
        let mxcsr = ctx.ctx.bitwise_or(mxcsr, fz_sel);

        // X86 round modes:  nearest, negative, positive, zero
        // ARM round modes:  nearest, positive, negative, zero
        // The bit order is reversed, so RMode bit 0 -> Rhi and RMode bit 1 -> Rlo.
        let rhi = ctx.ctx.const_i32(mxcsr::RHI);
        let r0_sel = ctx.ctx.conditional_select(r0, rhi, zero);
        let mxcsr = ctx.ctx.bitwise_or(mxcsr, r0_sel);

        let rlo = ctx.ctx.const_i32(mxcsr::RLO);
        let r1_sel = ctx.ctx.conditional_select(r1, rlo, zero);
        let mxcsr = ctx.ctx.bitwise_or(mxcsr, r1_sel);

        // host_set_mxcsr(mxcsr)
        emit_native_call(
            ctx,
            host_set_mxcsr as *const (),
            OperandType::None,
            &[mxcsr],
        );
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        let _ = ctx;
    }
}

/// Re-sync the host MXCSR after a guest `MSR FPCR` within an FP block. Identical
/// to [`emit_enter_arm_fp_mode`]; named for the call site (C# `UpdateArmFpMode`).
pub fn emit_update_arm_fp_mode(ctx: &mut ArmEmitterContext) {
    emit_enter_arm_fp_mode(ctx);
}

/// Emit code to restore the host default FP mode (round-to-nearest, no
/// flush-to-zero) before returning to the host. No-op on non-x86.
pub fn emit_exit_arm_fp_mode(ctx: &mut ArmEmitterContext) {
    #[cfg(target_arch = "x86_64")]
    {
        use super::inst_emit_simd_helper::emit_native_call;

        let mxcsr = emit_native_call(ctx, host_get_mxcsr as *const (), OperandType::I32, &[]);
        let clear = ctx.ctx.const_i32(!mxcsr::MODE_MASK);
        let mxcsr = ctx.ctx.bitwise_and(mxcsr, clear);
        emit_native_call(
            ctx,
            host_set_mxcsr as *const (),
            OperandType::None,
            &[mxcsr],
        );
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        let _ = ctx;
    }
}
