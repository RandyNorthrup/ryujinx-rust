// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! Core soft-float infrastructure: estimate tables and exception handling.

use crate::state::{ExecutionContext, FpException, FpRoundingMode, Fpcr, Fpsr};
use std::sync::LazyLock;

// =========================================================================
// Estimate tables (built once at startup)
// =========================================================================

pub static RECIP_ESTIMATE_TABLE: LazyLock<[u8; 256]> = LazyLock::new(build_recip_estimate_table);
pub static RECIP_SQRT_ESTIMATE_TABLE: LazyLock<[u8; 384]> =
    LazyLock::new(build_recip_sqrt_estimate_table);

fn build_recip_estimate_table() -> [u8; 256] {
    let mut tbl = [0u8; 256];

    for idx in 0..256u32 {
        let src = idx + 256;
        debug_assert!((256..512).contains(&src));

        let src = (src << 1) + 1;
        let aux = (1u32 << 19) / src;
        let dst = (aux + 1) >> 1;

        debug_assert!((256..512).contains(&dst));
        tbl[idx as usize] = (dst - 256) as u8;
    }

    tbl
}

fn build_recip_sqrt_estimate_table() -> [u8; 384] {
    let mut tbl = [0u8; 384];

    for idx in 0..384u32 {
        let src = idx + 128;
        debug_assert!((128..512).contains(&src));

        let src = if src < 256 {
            (src << 1) + 1
        } else {
            let s = (src >> 1) << 1;
            (s + 1) << 1
        };

        let mut aux = 512u32;
        while src.wrapping_mul(aux + 1).wrapping_mul(aux + 1) < (1u32 << 28) {
            aux += 1;
        }

        let dst = (aux + 1) >> 1;
        debug_assert!((256..512).contains(&dst));
        tbl[idx as usize] = (dst - 256) as u8;
    }

    tbl
}

// =========================================================================
// Integer reciprocal / reciprocal-sqrt estimates (ARM UnsignedRecipEstimate /
// UnsignedRSqrtEstimate -- the integer VRECPE / VRSQRTE).
//
// These are pure, context-free table lookups (no FPCR), so the JIT can call
// them directly per element. Upstream Ryujinx leaves the integer forms as
// `NotImplementedException`; these implement them so the emulator is complete.
// The `u64` ABI mirrors the other managed soft-fallback functions (the value is
// a zero-extended 32-bit element).
// =========================================================================

/// ARM `UnsignedRecipEstimate` of a 32-bit `operand` (integer VRECPE).
#[must_use]
pub extern "C" fn unsigned_recip_estimate(operand: u64) -> u64 {
    let operand = u32::try_from(operand & 0xFFFF_FFFF).unwrap_or(0);
    let result = if operand & 0x8000_0000 == 0 {
        // operand <= 0x7FFF_FFFF (real value < 0.5): the estimate saturates.
        u32::MAX
    } else {
        let idx = ((operand >> 23) & 0xFF) as usize;
        0x8000_0000 | (u32::from(RECIP_ESTIMATE_TABLE[idx]) << 23)
    };
    u64::from(result)
}

/// ARM `UnsignedRSqrtEstimate` of a 32-bit `operand` (integer VRSQRTE).
#[must_use]
pub extern "C" fn unsigned_rsqrt_estimate(operand: u64) -> u64 {
    let operand = u32::try_from(operand & 0xFFFF_FFFF).unwrap_or(0);
    let result = if operand & 0xC000_0000 == 0 {
        // bits[31:30] == 00 (real value < 0.25): the estimate saturates.
        u32::MAX
    } else {
        let idx = ((operand >> 23) & 0x1FF).saturating_sub(128) as usize;
        0x8000_0000 | (u32::from(RECIP_SQRT_ESTIMATE_TABLE[idx]) << 23)
    };
    u64::from(result)
}

// =========================================================================
// Exception processing
// =========================================================================

pub fn fp_process_exception(exc: FpException, context: &mut ExecutionContext) {
    fp_process_exception_fpcr(exc, context, context.fpcr);
}

pub fn fp_process_exception_fpcr(exc: FpException, context: &mut ExecutionContext, _fpcr: Fpcr) {
    // Accumulate the cumulative (sticky) FPSR exception flag for `exc`.
    //
    // ARMv8-A makes floating-point exception *trapping* optional, and the
    // Switch's Cortex-A57/A53 do not implement it: the FPCR trap-enable bits
    // (bits 8..=15) are RES0, so guest code cannot arm a trap and none is ever
    // delivered to it. When trapping is unsupported the architecture still sets
    // the cumulative (sticky) flag, which is exactly what we do here -- whether
    // or not a trap bit happens to be set in the emulated FPCR.
    //
    // Upstream Ryujinx throws `NotImplementedException` for the trap-enabled
    // case; modelling the real no-trap hardware behaviour closes that gap.
    // `_fpcr` is retained for API parity (and for if explicit trap delivery to a
    // guest signal handler is ever added).
    context.fpsr |= Fpsr::from_bits_retain(1 << (exc as u32));
}

// =========================================================================
// FPCR rounding-mode helper
// =========================================================================

#[must_use]
pub fn fpcr_rounding_mode(fpcr: Fpcr) -> FpRoundingMode {
    const RMODE_SHIFT: u32 = 22;
    let rm = (fpcr.bits() >> RMODE_SHIFT) & 3;
    match rm {
        0 => FpRoundingMode::ToNearest,
        1 => FpRoundingMode::TowardsPlusInfinity,
        2 => FpRoundingMode::TowardsMinusInfinity,
        3 => FpRoundingMode::TowardsZero,
        _ => unreachable!(),
    }
}

#[cfg(test)]
mod tests {
    use super::{unsigned_recip_estimate, unsigned_rsqrt_estimate};

    #[test]
    fn recip_estimate_saturates_below_half_and_uses_the_table() {
        // operand < 0.5 (bit31 clear) -> all ones.
        assert_eq!(unsigned_recip_estimate(0x7FFF_FFFF), 0xFFFF_FFFF);
        assert_eq!(unsigned_recip_estimate(0), 0xFFFF_FFFF);
        // operand >= 0.5 -> a table-derived estimate with bit31 set.
        let r = unsigned_recip_estimate(0x8000_0000);
        assert_ne!(r, 0xFFFF_FFFF);
        assert_eq!(r & 0x8000_0000, 0x8000_0000);
        // Estimate decreases as the operand grows (reciprocal is monotonic).
        assert!(unsigned_recip_estimate(0x8000_0000) >= unsigned_recip_estimate(0xC000_0000));
        // The high 32 bits are always zero (it is a 32-bit result).
        assert_eq!(unsigned_recip_estimate(0x8000_0000) >> 32, 0);
    }

    #[test]
    fn fp_exception_accumulates_sticky_flag_even_with_a_trap_bit_set() {
        use crate::state::{ExecutionContext, FpException, Fpcr, Fpsr};
        let mut ctx = ExecutionContext::default();
        // Arm the InvalidOp trap-enable bit (bit 8); real Switch HW ignores it
        // (RES0). This must NOT panic (upstream throws here) and must set the
        // cumulative InvalidOp flag (bit 0).
        super::fp_process_exception_fpcr(
            FpException::InvalidOp,
            &mut ctx,
            Fpcr::from_bits_retain(1 << 8),
        );
        assert!(
            ctx.fpsr.contains(Fpsr::from_bits_retain(1)),
            "InvalidOp sticky flag set"
        );
        // A different exception accumulates without clearing the first.
        super::fp_process_exception_fpcr(
            FpException::DivideByZero,
            &mut ctx,
            Fpcr::from_bits_retain(0),
        );
        assert!(
            ctx.fpsr.contains(Fpsr::from_bits_retain(1)),
            "InvalidOp still set"
        );
        assert!(
            ctx.fpsr.contains(Fpsr::from_bits_retain(1 << 1)),
            "DivideByZero set"
        );
    }

    #[test]
    fn rsqrt_estimate_saturates_below_quarter_and_uses_the_table() {
        // bits[31:30] == 00 (operand < 0.25) -> all ones.
        assert_eq!(unsigned_rsqrt_estimate(0x3FFF_FFFF), 0xFFFF_FFFF);
        assert_eq!(unsigned_rsqrt_estimate(0), 0xFFFF_FFFF);
        // Otherwise a table-derived estimate with bit31 set; index stays in range
        // across the whole valid operand span (no panic).
        for operand in [0x4000_0000u64, 0x8000_0000, 0xC000_0000, 0xFFFF_FFFF] {
            let r = unsigned_rsqrt_estimate(operand);
            assert_eq!(r & 0x8000_0000, 0x8000_0000);
            assert_eq!(r >> 32, 0);
        }
    }
}
