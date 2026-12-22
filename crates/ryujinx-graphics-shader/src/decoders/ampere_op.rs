// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! 128-bit Ampere (`SM86`/`SM87`, Switch 2 / T239) instruction bitfield view.
//!
//! Bitfield layout follows NVIDIA Ampere SASS / Mesa NAK SM70+ encodings.

use super::inst_op::InstOp;

/// One 128-bit Ampere (`SM86`/`SM87`) instruction word pair.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AmpereOp {
    /// Lower 64 bits (`bits 0..64`).
    pub lo: u64,
    /// Upper 64 bits (`bits 64..128`).
    pub hi: u64,
}

impl AmpereOp {
    /// Creates an `AmpereOp` from its low and high 64-bit words.
    #[must_use]
    pub const fn new(lo: u64, hi: u64) -> Self {
        Self { lo, hi }
    }

    /// Creates an `AmpereOp` from a decoded [`InstOp`].
    #[must_use]
    pub const fn from_inst(op: &InstOp) -> Self {
        Self {
            lo: op.raw_op_code,
            hi: op.raw_op_code_hi,
        }
    }

    /// Extracts unsigned bits `[lo, hi)` (width at most 64 bits).
    #[must_use]
    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
    pub const fn field(self, lo: u32, hi: u32) -> u64 {
        let v: u128 = ((self.hi as u128) << 64) | (self.lo as u128);
        let n = hi - lo;
        let mask: u128 = if n >= 64 {
            u64::MAX as u128
        } else {
            (1u128 << n) - 1
        };
        ((v >> lo) & mask) as u64
    }

    /// Extracts unsigned bits `[lo, hi)` as `i32`.
    #[must_use]
    #[allow(clippy::cast_possible_truncation, clippy::cast_possible_wrap)]
    pub const fn bits(self, lo: u32, hi: u32) -> i32 {
        self.field(lo, hi) as i32
    }

    /// Extracts a single bit `n` as `bool`.
    #[must_use]
    pub const fn bit(self, n: u32) -> bool {
        self.field(n, n + 1) != 0
    }

    /// Extracts signed (two's-complement sign-extended) bits `[lo, hi)` as `i64`.
    #[must_use]
    #[allow(clippy::cast_possible_wrap)]
    pub const fn signed_field(self, lo: u32, hi: u32) -> i64 {
        let n = hi - lo;
        let shift = 64 - n;
        ((self.field(lo, hi) << shift) as i64) >> shift
    }

    /// 12-bit instruction opcode (`bits 0..12`).
    #[must_use]
    #[allow(clippy::cast_possible_truncation)]
    pub const fn opcode(self) -> u16 {
        (self.lo & 0xfff) as u16
    }

    /// 3-bit ALU operand form (`bits 9..12`).
    ///
    /// 1 = R-R, 2 = R-imm (C slot), 3 = R-cbuf (C slot), 4 = imm, 5 = cbuf,
    /// 6 = UR, 7 = UR (C slot).
    #[must_use]
    pub const fn form(self) -> i32 {
        self.bits(9, 12)
    }

    /// 3-bit guard predicate index (`bits 12..15`).
    #[must_use]
    pub const fn pred(self) -> i32 {
        self.bits(12, 15)
    }

    /// Guard predicate negation flag (`bit 15`).
    #[must_use]
    pub const fn pred_inv(self) -> bool {
        self.bit(15)
    }

    /// Destination register index (`bits 16..24`).
    #[must_use]
    pub const fn rd(self) -> i32 {
        self.bits(16, 24)
    }

    /// Source A register index (`bits 24..32`).
    #[must_use]
    pub const fn ra(self) -> i32 {
        self.bits(24, 32)
    }

    /// Source B register index (`bits 32..40`).
    #[must_use]
    pub const fn rb(self) -> i32 {
        self.bits(32, 40)
    }

    /// Source C register index (`bits 64..72`).
    #[must_use]
    pub const fn rc(self) -> i32 {
        self.bits(64, 72)
    }

    /// 32-bit immediate (`bits 32..64`).
    #[must_use]
    #[allow(clippy::cast_possible_truncation)]
    pub const fn imm32(self) -> u32 {
        (self.lo >> 32) as u32
    }

    /// Signed byte offset for branch-like instructions (`bits 34..82`, word-scaled).
    #[must_use]
    pub const fn branch_offset(self) -> i64 {
        self.signed_field(34, 82).wrapping_mul(4)
    }
}
