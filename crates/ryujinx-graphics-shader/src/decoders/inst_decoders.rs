// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! Decoded instruction bit-field accessors.
//!
//! Each struct wraps a raw `u64` opcode word and provides typed accessor
//! methods for individual bit-fields defined by the Maxwell/Turing ISA.
//!
//! This file is auto-generated from `InstDecoders.cs`.

#![allow(
    clippy::cast_possible_truncation,
    clippy::inline_always,
    clippy::missing_const_for_fn,
    clippy::unreadable_literal,
    unsafe_code
)]

/// Decoded `InstConditional` instruction.
#[derive(Clone, Copy)]
pub struct InstConditional(u64);

impl InstConditional {
    /// Creates a new decoder from a raw opcode word.
    #[inline(always)]
    #[must_use]
    pub const fn new(opcode: u64) -> Self {
        Self(opcode)
    }
    #[inline(always)]
    #[must_use]
    pub fn pred(self) -> u32 {
        ((self.0 >> 16) & 0x7) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn pred_inv(self) -> bool {
        (self.0 & 0x80000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn ccc(self) -> super::operand_enums::Ccc {
        unsafe { core::mem::transmute((self.0 & 0x1F) as u8) }
    }
}

/// Decoded `InstAl2p` instruction.
#[derive(Clone, Copy)]
pub struct InstAl2p(u64);

impl InstAl2p {
    /// Creates a new decoder from a raw opcode word.
    #[inline(always)]
    #[must_use]
    pub const fn new(opcode: u64) -> Self {
        Self(opcode)
    }
    #[inline(always)]
    #[must_use]
    pub fn dest(self) -> u32 {
        (self.0 & 0xFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn src_a(self) -> u32 {
        ((self.0 >> 8) & 0xFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn pred(self) -> u32 {
        ((self.0 >> 16) & 0x7) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn pred_inv(self) -> bool {
        (self.0 & 0x80000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn al_size(self) -> super::operand_enums::AlSize {
        unsafe { core::mem::transmute(((self.0 >> 47) & 0x3) as u8) }
    }
    #[inline(always)]
    #[must_use]
    pub fn aio(self) -> bool {
        (self.0 & 0x100000000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn imm11(self) -> u32 {
        ((self.0 >> 20) & 0x7FF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn dest_pred(self) -> u32 {
        ((self.0 >> 44) & 0x7) as u32
    }
}

/// Decoded `InstAld` instruction.
#[derive(Clone, Copy)]
pub struct InstAld(u64);

impl InstAld {
    /// Creates a new decoder from a raw opcode word.
    #[inline(always)]
    #[must_use]
    pub const fn new(opcode: u64) -> Self {
        Self(opcode)
    }
    #[inline(always)]
    #[must_use]
    pub fn dest(self) -> u32 {
        (self.0 & 0xFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn src_a(self) -> u32 {
        ((self.0 >> 8) & 0xFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn src_b(self) -> u32 {
        ((self.0 >> 39) & 0xFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn pred(self) -> u32 {
        ((self.0 >> 16) & 0x7) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn pred_inv(self) -> bool {
        (self.0 & 0x80000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn imm11(self) -> u32 {
        ((self.0 >> 20) & 0x7FF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn p(self) -> bool {
        (self.0 & 0x80000000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn o(self) -> bool {
        (self.0 & 0x100000000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn al_size(self) -> super::operand_enums::AlSize {
        unsafe { core::mem::transmute(((self.0 >> 47) & 0x3) as u8) }
    }
    #[inline(always)]
    #[must_use]
    pub fn phys(self) -> bool {
        !self.p() && self.imm11() == 0 && self.src_a() != 255
    }
}

/// Decoded `InstAst` instruction.
#[derive(Clone, Copy)]
pub struct InstAst(u64);

impl InstAst {
    /// Creates a new decoder from a raw opcode word.
    #[inline(always)]
    #[must_use]
    pub const fn new(opcode: u64) -> Self {
        Self(opcode)
    }
    #[inline(always)]
    #[must_use]
    pub fn src_a(self) -> u32 {
        ((self.0 >> 8) & 0xFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn src_b(self) -> u32 {
        (self.0 & 0xFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn src_c(self) -> u32 {
        ((self.0 >> 39) & 0xFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn pred(self) -> u32 {
        ((self.0 >> 16) & 0x7) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn pred_inv(self) -> bool {
        (self.0 & 0x80000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn imm11(self) -> u32 {
        ((self.0 >> 20) & 0x7FF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn p(self) -> bool {
        (self.0 & 0x80000000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn al_size(self) -> super::operand_enums::AlSize {
        unsafe { core::mem::transmute(((self.0 >> 47) & 0x3) as u8) }
    }
    #[inline(always)]
    #[must_use]
    pub fn phys(self) -> bool {
        !self.p() && self.imm11() == 0 && self.src_a() != 255
    }
}

/// Decoded `InstAtom` instruction.
#[derive(Clone, Copy)]
pub struct InstAtom(u64);

impl InstAtom {
    /// Creates a new decoder from a raw opcode word.
    #[inline(always)]
    #[must_use]
    pub const fn new(opcode: u64) -> Self {
        Self(opcode)
    }
    #[inline(always)]
    #[must_use]
    pub fn dest(self) -> u32 {
        (self.0 & 0xFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn src_a(self) -> u32 {
        ((self.0 >> 8) & 0xFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn src_b(self) -> u32 {
        ((self.0 >> 20) & 0xFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn pred(self) -> u32 {
        ((self.0 >> 16) & 0x7) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn pred_inv(self) -> bool {
        (self.0 & 0x80000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn imm20(self) -> u32 {
        ((self.0 >> 28) & 0xFFFFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn size(self) -> super::operand_enums::AtomSize {
        super::operand_enums::AtomSize::from(((self.0 >> 49) & 0x7) as u8)
    }
    #[inline(always)]
    #[must_use]
    pub fn op(self) -> super::operand_enums::AtomOp {
        super::operand_enums::AtomOp::from(((self.0 >> 52) & 0xF) as u8)
    }
    #[inline(always)]
    #[must_use]
    pub fn e(self) -> bool {
        (self.0 & 0x1000000000000) != 0
    }
}

/// Decoded `InstAtomCas` instruction.
#[derive(Clone, Copy)]
pub struct InstAtomCas(u64);

impl InstAtomCas {
    /// Creates a new decoder from a raw opcode word.
    #[inline(always)]
    #[must_use]
    pub const fn new(opcode: u64) -> Self {
        Self(opcode)
    }
    #[inline(always)]
    #[must_use]
    pub fn dest(self) -> u32 {
        (self.0 & 0xFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn src_a(self) -> u32 {
        ((self.0 >> 8) & 0xFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn src_b(self) -> u32 {
        ((self.0 >> 20) & 0xFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn pred(self) -> u32 {
        ((self.0 >> 16) & 0x7) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn pred_inv(self) -> bool {
        (self.0 & 0x80000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn imm20(self) -> u32 {
        ((self.0 >> 28) & 0xFFFFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn bc_rz(self) -> u32 {
        ((self.0 >> 50) & 0x3) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn e(self) -> bool {
        (self.0 & 0x1000000000000) != 0
    }
}

/// Decoded `InstAtoms` instruction.
#[derive(Clone, Copy)]
pub struct InstAtoms(u64);

impl InstAtoms {
    /// Creates a new decoder from a raw opcode word.
    #[inline(always)]
    #[must_use]
    pub const fn new(opcode: u64) -> Self {
        Self(opcode)
    }
    #[inline(always)]
    #[must_use]
    pub fn dest(self) -> u32 {
        (self.0 & 0xFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn src_a(self) -> u32 {
        ((self.0 >> 8) & 0xFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn src_b(self) -> u32 {
        ((self.0 >> 20) & 0xFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn pred(self) -> u32 {
        ((self.0 >> 16) & 0x7) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn pred_inv(self) -> bool {
        (self.0 & 0x80000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn imm22(self) -> u32 {
        ((self.0 >> 30) & 0x3FFFFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn atoms_size(self) -> super::operand_enums::AtomsSize {
        unsafe { core::mem::transmute(((self.0 >> 28) & 0x3) as u8) }
    }
    #[inline(always)]
    #[must_use]
    pub fn atom_op(self) -> super::operand_enums::AtomOp {
        super::operand_enums::AtomOp::from(((self.0 >> 52) & 0xF) as u8)
    }
}

/// Decoded `InstAtomsCas` instruction.
#[derive(Clone, Copy)]
pub struct InstAtomsCas(u64);

impl InstAtomsCas {
    /// Creates a new decoder from a raw opcode word.
    #[inline(always)]
    #[must_use]
    pub const fn new(opcode: u64) -> Self {
        Self(opcode)
    }
    #[inline(always)]
    #[must_use]
    pub fn dest(self) -> u32 {
        (self.0 & 0xFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn src_a(self) -> u32 {
        ((self.0 >> 8) & 0xFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn src_b(self) -> u32 {
        ((self.0 >> 20) & 0xFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn pred(self) -> u32 {
        ((self.0 >> 16) & 0x7) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn pred_inv(self) -> bool {
        (self.0 & 0x80000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn atoms_bc_rz(self) -> u32 {
        ((self.0 >> 28) & 0x3) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn imm22(self) -> u32 {
        ((self.0 >> 30) & 0x3FFFFF) as u32
    }
}

/// Decoded `InstB2r` instruction.
#[derive(Clone, Copy)]
pub struct InstB2r(u64);

impl InstB2r {
    /// Creates a new decoder from a raw opcode word.
    #[inline(always)]
    #[must_use]
    pub const fn new(opcode: u64) -> Self {
        Self(opcode)
    }
    #[inline(always)]
    #[must_use]
    pub fn dest(self) -> u32 {
        (self.0 & 0xFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn dest_pred(self) -> u32 {
        ((self.0 >> 45) & 0x7) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn src_a(self) -> u32 {
        ((self.0 >> 8) & 0xFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn pred(self) -> u32 {
        ((self.0 >> 16) & 0x7) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn pred_inv(self) -> bool {
        (self.0 & 0x80000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn mode(self) -> super::operand_enums::BarMode {
        super::operand_enums::BarMode::from(((self.0 >> 32) & 0x3) as u8)
    }
}

/// Decoded `InstBar` instruction.
#[derive(Clone, Copy)]
pub struct InstBar(u64);

impl InstBar {
    /// Creates a new decoder from a raw opcode word.
    #[inline(always)]
    #[must_use]
    pub const fn new(opcode: u64) -> Self {
        Self(opcode)
    }
    #[inline(always)]
    #[must_use]
    pub fn src_a(self) -> u32 {
        ((self.0 >> 8) & 0xFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn imm12(self) -> u32 {
        ((self.0 >> 20) & 0xFFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn pred(self) -> u32 {
        ((self.0 >> 16) & 0x7) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn pred_inv(self) -> bool {
        (self.0 & 0x80000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn src_pred_inv(self) -> bool {
        (self.0 & 0x40000000000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn src_pred(self) -> u32 {
        ((self.0 >> 39) & 0x7) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn bar_op(self) -> super::operand_enums::BarOp {
        super::operand_enums::BarOp::from(((self.0 >> 32) & 0x7) as u8)
    }
    #[inline(always)]
    #[must_use]
    pub fn bar_red_op(self) -> super::operand_enums::BarRedOp {
        super::operand_enums::BarRedOp::from(((self.0 >> 35) & 0x3) as u8)
    }
    #[inline(always)]
    #[must_use]
    pub fn a_fix_bar(self) -> bool {
        (self.0 & 0x100000000000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn b_fix_bar(self) -> bool {
        (self.0 & 0x80000000000) != 0
    }
}

/// Decoded `InstBfeR` instruction.
#[derive(Clone, Copy)]
pub struct InstBfeR(u64);

impl InstBfeR {
    /// Creates a new decoder from a raw opcode word.
    #[inline(always)]
    #[must_use]
    pub const fn new(opcode: u64) -> Self {
        Self(opcode)
    }
    #[inline(always)]
    #[must_use]
    pub fn dest(self) -> u32 {
        (self.0 & 0xFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn src_a(self) -> u32 {
        ((self.0 >> 8) & 0xFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn src_b(self) -> u32 {
        ((self.0 >> 20) & 0xFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn pred(self) -> u32 {
        ((self.0 >> 16) & 0x7) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn pred_inv(self) -> bool {
        (self.0 & 0x80000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn write_cc(self) -> bool {
        (self.0 & 0x800000000000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn signed(self) -> bool {
        (self.0 & 0x1000000000000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn brev(self) -> bool {
        (self.0 & 0x10000000000) != 0
    }
}

/// Decoded `InstBfeI` instruction.
#[derive(Clone, Copy)]
pub struct InstBfeI(u64);

impl InstBfeI {
    /// Creates a new decoder from a raw opcode word.
    #[inline(always)]
    #[must_use]
    pub const fn new(opcode: u64) -> Self {
        Self(opcode)
    }
    #[inline(always)]
    #[must_use]
    pub fn dest(self) -> u32 {
        (self.0 & 0xFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn src_a(self) -> u32 {
        ((self.0 >> 8) & 0xFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn imm20(self) -> u32 {
        (((self.0 >> 37) & 0x80000) | ((self.0 >> 20) & 0x7FFFF)) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn pred(self) -> u32 {
        ((self.0 >> 16) & 0x7) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn pred_inv(self) -> bool {
        (self.0 & 0x80000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn write_cc(self) -> bool {
        (self.0 & 0x800000000000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn signed(self) -> bool {
        (self.0 & 0x1000000000000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn brev(self) -> bool {
        (self.0 & 0x10000000000) != 0
    }
}

/// Decoded `InstBfeC` instruction.
#[derive(Clone, Copy)]
pub struct InstBfeC(u64);

impl InstBfeC {
    /// Creates a new decoder from a raw opcode word.
    #[inline(always)]
    #[must_use]
    pub const fn new(opcode: u64) -> Self {
        Self(opcode)
    }
    #[inline(always)]
    #[must_use]
    pub fn dest(self) -> u32 {
        (self.0 & 0xFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn src_a(self) -> u32 {
        ((self.0 >> 8) & 0xFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn cbuf_slot(self) -> u32 {
        ((self.0 >> 34) & 0x1F) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn cbuf_offset(self) -> u32 {
        ((self.0 >> 20) & 0x3FFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn pred(self) -> u32 {
        ((self.0 >> 16) & 0x7) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn pred_inv(self) -> bool {
        (self.0 & 0x80000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn write_cc(self) -> bool {
        (self.0 & 0x800000000000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn signed(self) -> bool {
        (self.0 & 0x1000000000000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn brev(self) -> bool {
        (self.0 & 0x10000000000) != 0
    }
}

/// Decoded `InstBfiR` instruction.
#[derive(Clone, Copy)]
pub struct InstBfiR(u64);

impl InstBfiR {
    /// Creates a new decoder from a raw opcode word.
    #[inline(always)]
    #[must_use]
    pub const fn new(opcode: u64) -> Self {
        Self(opcode)
    }
    #[inline(always)]
    #[must_use]
    pub fn dest(self) -> u32 {
        (self.0 & 0xFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn src_a(self) -> u32 {
        ((self.0 >> 8) & 0xFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn src_b(self) -> u32 {
        ((self.0 >> 20) & 0xFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn src_c(self) -> u32 {
        ((self.0 >> 39) & 0xFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn pred(self) -> u32 {
        ((self.0 >> 16) & 0x7) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn pred_inv(self) -> bool {
        (self.0 & 0x80000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn write_cc(self) -> bool {
        (self.0 & 0x800000000000) != 0
    }
}

/// Decoded `InstBfiI` instruction.
#[derive(Clone, Copy)]
pub struct InstBfiI(u64);

impl InstBfiI {
    /// Creates a new decoder from a raw opcode word.
    #[inline(always)]
    #[must_use]
    pub const fn new(opcode: u64) -> Self {
        Self(opcode)
    }
    #[inline(always)]
    #[must_use]
    pub fn dest(self) -> u32 {
        (self.0 & 0xFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn src_a(self) -> u32 {
        ((self.0 >> 8) & 0xFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn imm20(self) -> u32 {
        (((self.0 >> 37) & 0x80000) | ((self.0 >> 20) & 0x7FFFF)) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn src_c(self) -> u32 {
        ((self.0 >> 39) & 0xFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn pred(self) -> u32 {
        ((self.0 >> 16) & 0x7) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn pred_inv(self) -> bool {
        (self.0 & 0x80000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn write_cc(self) -> bool {
        (self.0 & 0x800000000000) != 0
    }
}

/// Decoded `InstBfiC` instruction.
#[derive(Clone, Copy)]
pub struct InstBfiC(u64);

impl InstBfiC {
    /// Creates a new decoder from a raw opcode word.
    #[inline(always)]
    #[must_use]
    pub const fn new(opcode: u64) -> Self {
        Self(opcode)
    }
    #[inline(always)]
    #[must_use]
    pub fn dest(self) -> u32 {
        (self.0 & 0xFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn src_a(self) -> u32 {
        ((self.0 >> 8) & 0xFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn cbuf_slot(self) -> u32 {
        ((self.0 >> 34) & 0x1F) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn cbuf_offset(self) -> u32 {
        ((self.0 >> 20) & 0x3FFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn src_c(self) -> u32 {
        ((self.0 >> 39) & 0xFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn pred(self) -> u32 {
        ((self.0 >> 16) & 0x7) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn pred_inv(self) -> bool {
        (self.0 & 0x80000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn write_cc(self) -> bool {
        (self.0 & 0x800000000000) != 0
    }
}

/// Decoded `InstBfiRc` instruction.
#[derive(Clone, Copy)]
pub struct InstBfiRc(u64);

impl InstBfiRc {
    /// Creates a new decoder from a raw opcode word.
    #[inline(always)]
    #[must_use]
    pub const fn new(opcode: u64) -> Self {
        Self(opcode)
    }
    #[inline(always)]
    #[must_use]
    pub fn dest(self) -> u32 {
        (self.0 & 0xFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn src_a(self) -> u32 {
        ((self.0 >> 8) & 0xFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn src_c(self) -> u32 {
        ((self.0 >> 39) & 0xFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn cbuf_slot(self) -> u32 {
        ((self.0 >> 34) & 0x1F) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn cbuf_offset(self) -> u32 {
        ((self.0 >> 20) & 0x3FFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn pred(self) -> u32 {
        ((self.0 >> 16) & 0x7) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn pred_inv(self) -> bool {
        (self.0 & 0x80000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn write_cc(self) -> bool {
        (self.0 & 0x800000000000) != 0
    }
}

/// Decoded `InstBpt` instruction.
#[derive(Clone, Copy)]
pub struct InstBpt(u64);

impl InstBpt {
    /// Creates a new decoder from a raw opcode word.
    #[inline(always)]
    #[must_use]
    pub const fn new(opcode: u64) -> Self {
        Self(opcode)
    }
    #[inline(always)]
    #[must_use]
    pub fn imm20(self) -> u32 {
        ((self.0 >> 20) & 0xFFFFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn bpt(self) -> super::operand_enums::BptOp {
        super::operand_enums::BptOp::from(((self.0 >> 6) & 0x7) as u8)
    }
}

/// Decoded `InstBra` instruction.
#[derive(Clone, Copy)]
pub struct InstBra(u64);

impl InstBra {
    /// Creates a new decoder from a raw opcode word.
    #[inline(always)]
    #[must_use]
    pub const fn new(opcode: u64) -> Self {
        Self(opcode)
    }
    #[inline(always)]
    #[must_use]
    pub fn pred(self) -> u32 {
        ((self.0 >> 16) & 0x7) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn pred_inv(self) -> bool {
        (self.0 & 0x80000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn ccc(self) -> super::operand_enums::Ccc {
        unsafe { core::mem::transmute((self.0 & 0x1F) as u8) }
    }
    #[inline(always)]
    #[must_use]
    pub fn imm24(self) -> u32 {
        ((self.0 >> 20) & 0xFFFFFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn ca(self) -> bool {
        (self.0 & 0x20) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn lmt(self) -> bool {
        (self.0 & 0x40) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn u(self) -> bool {
        (self.0 & 0x80) != 0
    }
}

/// Decoded `InstBrk` instruction.
#[derive(Clone, Copy)]
pub struct InstBrk(u64);

impl InstBrk {
    /// Creates a new decoder from a raw opcode word.
    #[inline(always)]
    #[must_use]
    pub const fn new(opcode: u64) -> Self {
        Self(opcode)
    }
    #[inline(always)]
    #[must_use]
    pub fn pred(self) -> u32 {
        ((self.0 >> 16) & 0x7) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn pred_inv(self) -> bool {
        (self.0 & 0x80000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn ccc(self) -> super::operand_enums::Ccc {
        unsafe { core::mem::transmute((self.0 & 0x1F) as u8) }
    }
}

/// Decoded `InstBrx` instruction.
#[derive(Clone, Copy)]
pub struct InstBrx(u64);

impl InstBrx {
    /// Creates a new decoder from a raw opcode word.
    #[inline(always)]
    #[must_use]
    pub const fn new(opcode: u64) -> Self {
        Self(opcode)
    }
    #[inline(always)]
    #[must_use]
    pub fn src_a(self) -> u32 {
        ((self.0 >> 8) & 0xFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn pred(self) -> u32 {
        ((self.0 >> 16) & 0x7) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn pred_inv(self) -> bool {
        (self.0 & 0x80000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn ccc(self) -> super::operand_enums::Ccc {
        unsafe { core::mem::transmute((self.0 & 0x1F) as u8) }
    }
    #[inline(always)]
    #[must_use]
    pub fn imm24(self) -> u32 {
        ((self.0 >> 20) & 0xFFFFFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn ca(self) -> bool {
        (self.0 & 0x20) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn lmt(self) -> bool {
        (self.0 & 0x40) != 0
    }
}

/// Decoded `InstCal` instruction.
#[derive(Clone, Copy)]
pub struct InstCal(u64);

impl InstCal {
    /// Creates a new decoder from a raw opcode word.
    #[inline(always)]
    #[must_use]
    pub const fn new(opcode: u64) -> Self {
        Self(opcode)
    }
    #[inline(always)]
    #[must_use]
    pub fn ca(self) -> bool {
        (self.0 & 0x20) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn imm24(self) -> u32 {
        ((self.0 >> 20) & 0xFFFFFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn inc(self) -> bool {
        (self.0 & 0x40) != 0
    }
}

/// Decoded `InstCctl` instruction.
#[derive(Clone, Copy)]
pub struct InstCctl(u64);

impl InstCctl {
    /// Creates a new decoder from a raw opcode word.
    #[inline(always)]
    #[must_use]
    pub const fn new(opcode: u64) -> Self {
        Self(opcode)
    }
    #[inline(always)]
    #[must_use]
    pub fn src_a(self) -> u32 {
        ((self.0 >> 8) & 0xFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn pred(self) -> u32 {
        ((self.0 >> 16) & 0x7) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn pred_inv(self) -> bool {
        (self.0 & 0x80000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn imm30(self) -> u32 {
        ((self.0 >> 22) & 0x3FFFFFFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn e(self) -> bool {
        (self.0 & 0x10000000000000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn cache(self) -> super::operand_enums::CacheType {
        super::operand_enums::CacheType::from(((self.0 >> 4) & 0x7) as u8)
    }
    #[inline(always)]
    #[must_use]
    pub fn cctl_op(self) -> super::operand_enums::CctlOp {
        super::operand_enums::CctlOp::from((self.0 & 0xF) as u8)
    }
}

/// Decoded `InstCctll` instruction.
#[derive(Clone, Copy)]
pub struct InstCctll(u64);

impl InstCctll {
    /// Creates a new decoder from a raw opcode word.
    #[inline(always)]
    #[must_use]
    pub const fn new(opcode: u64) -> Self {
        Self(opcode)
    }
    #[inline(always)]
    #[must_use]
    pub fn src_a(self) -> u32 {
        ((self.0 >> 8) & 0xFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn pred(self) -> u32 {
        ((self.0 >> 16) & 0x7) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn pred_inv(self) -> bool {
        (self.0 & 0x80000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn imm22(self) -> u32 {
        ((self.0 >> 22) & 0x3FFFFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn cache(self) -> u32 {
        ((self.0 >> 4) & 0x3) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn cctl_op(self) -> super::operand_enums::CctlOp {
        super::operand_enums::CctlOp::from((self.0 & 0xF) as u8)
    }
}

/// Decoded `InstCctlt` instruction.
#[derive(Clone, Copy)]
pub struct InstCctlt(u64);

impl InstCctlt {
    /// Creates a new decoder from a raw opcode word.
    #[inline(always)]
    #[must_use]
    pub const fn new(opcode: u64) -> Self {
        Self(opcode)
    }
    #[inline(always)]
    #[must_use]
    pub fn pred(self) -> u32 {
        ((self.0 >> 16) & 0x7) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn pred_inv(self) -> bool {
        (self.0 & 0x80000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn ts_idx13(self) -> u32 {
        ((self.0 >> 36) & 0x1FFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn cctlt_op(self) -> super::operand_enums::CctltOp {
        super::operand_enums::CctltOp::from((self.0 & 0x3) as u8)
    }
}

/// Decoded `InstCctltR` instruction.
#[derive(Clone, Copy)]
pub struct InstCctltR(u64);

impl InstCctltR {
    /// Creates a new decoder from a raw opcode word.
    #[inline(always)]
    #[must_use]
    pub const fn new(opcode: u64) -> Self {
        Self(opcode)
    }
    #[inline(always)]
    #[must_use]
    pub fn src_c(self) -> u32 {
        ((self.0 >> 39) & 0xFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn cctlt_op(self) -> super::operand_enums::CctltOp {
        super::operand_enums::CctltOp::from((self.0 & 0x3) as u8)
    }
}

/// Decoded `InstCont` instruction.
#[derive(Clone, Copy)]
pub struct InstCont(u64);

impl InstCont {
    /// Creates a new decoder from a raw opcode word.
    #[inline(always)]
    #[must_use]
    pub const fn new(opcode: u64) -> Self {
        Self(opcode)
    }
    #[inline(always)]
    #[must_use]
    pub fn pred(self) -> u32 {
        ((self.0 >> 16) & 0x7) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn pred_inv(self) -> bool {
        (self.0 & 0x80000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn ccc(self) -> super::operand_enums::Ccc {
        unsafe { core::mem::transmute((self.0 & 0x1F) as u8) }
    }
}

/// Decoded `InstCset` instruction.
#[derive(Clone, Copy)]
pub struct InstCset(u64);

impl InstCset {
    /// Creates a new decoder from a raw opcode word.
    #[inline(always)]
    #[must_use]
    pub const fn new(opcode: u64) -> Self {
        Self(opcode)
    }
    #[inline(always)]
    #[must_use]
    pub fn dest(self) -> u32 {
        (self.0 & 0xFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn pred(self) -> u32 {
        ((self.0 >> 16) & 0x7) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn pred_inv(self) -> bool {
        (self.0 & 0x80000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn write_cc(self) -> bool {
        (self.0 & 0x800000000000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn ccc(self) -> super::operand_enums::Ccc {
        unsafe { core::mem::transmute(((self.0 >> 8) & 0x1F) as u8) }
    }
    #[inline(always)]
    #[must_use]
    pub fn src_pred(self) -> u32 {
        ((self.0 >> 39) & 0x7) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn src_pred_inv(self) -> bool {
        (self.0 & 0x40000000000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn b_val(self) -> bool {
        (self.0 & 0x100000000000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn bop(self) -> super::operand_enums::BoolOp {
        super::operand_enums::BoolOp::from(((self.0 >> 45) & 0x3) as u8)
    }
}

/// Decoded `InstCsetp` instruction.
#[derive(Clone, Copy)]
pub struct InstCsetp(u64);

impl InstCsetp {
    /// Creates a new decoder from a raw opcode word.
    #[inline(always)]
    #[must_use]
    pub const fn new(opcode: u64) -> Self {
        Self(opcode)
    }
    #[inline(always)]
    #[must_use]
    pub fn pred(self) -> u32 {
        ((self.0 >> 16) & 0x7) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn pred_inv(self) -> bool {
        (self.0 & 0x80000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn write_cc(self) -> bool {
        (self.0 & 0x800000000000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn ccc(self) -> super::operand_enums::Ccc {
        unsafe { core::mem::transmute(((self.0 >> 8) & 0x1F) as u8) }
    }
    #[inline(always)]
    #[must_use]
    pub fn dest_pred(self) -> u32 {
        ((self.0 >> 3) & 0x7) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn dest_pred_inv(self) -> u32 {
        (self.0 & 0x7) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn src_pred(self) -> u32 {
        ((self.0 >> 39) & 0x7) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn src_pred_inv(self) -> bool {
        (self.0 & 0x40000000000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn bop(self) -> super::operand_enums::BoolOp {
        super::operand_enums::BoolOp::from(((self.0 >> 45) & 0x3) as u8)
    }
}

/// Decoded `InstCs2r` instruction.
#[derive(Clone, Copy)]
pub struct InstCs2r(u64);

impl InstCs2r {
    /// Creates a new decoder from a raw opcode word.
    #[inline(always)]
    #[must_use]
    pub const fn new(opcode: u64) -> Self {
        Self(opcode)
    }
    #[inline(always)]
    #[must_use]
    pub fn dest(self) -> u32 {
        (self.0 & 0xFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn pred(self) -> u32 {
        ((self.0 >> 16) & 0x7) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn pred_inv(self) -> bool {
        (self.0 & 0x80000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn s_reg(self) -> super::operand_enums::SReg {
        super::operand_enums::SReg::from(((self.0 >> 20) & 0xFF) as u8)
    }
}

/// Decoded `InstDaddR` instruction.
#[derive(Clone, Copy)]
pub struct InstDaddR(u64);

impl InstDaddR {
    /// Creates a new decoder from a raw opcode word.
    #[inline(always)]
    #[must_use]
    pub const fn new(opcode: u64) -> Self {
        Self(opcode)
    }
    #[inline(always)]
    #[must_use]
    pub fn dest(self) -> u32 {
        (self.0 & 0xFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn src_a(self) -> u32 {
        ((self.0 >> 8) & 0xFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn src_b(self) -> u32 {
        ((self.0 >> 20) & 0xFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn pred(self) -> u32 {
        ((self.0 >> 16) & 0x7) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn pred_inv(self) -> bool {
        (self.0 & 0x80000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn write_cc(self) -> bool {
        (self.0 & 0x800000000000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn abs_b(self) -> bool {
        (self.0 & 0x2000000000000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn neg_a(self) -> bool {
        (self.0 & 0x1000000000000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn abs_a(self) -> bool {
        (self.0 & 0x400000000000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn neg_b(self) -> bool {
        (self.0 & 0x200000000000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn round_mode(self) -> super::operand_enums::RoundMode {
        unsafe { core::mem::transmute(((self.0 >> 39) & 0x3) as u8) }
    }
}

/// Decoded `InstDaddI` instruction.
#[derive(Clone, Copy)]
pub struct InstDaddI(u64);

impl InstDaddI {
    /// Creates a new decoder from a raw opcode word.
    #[inline(always)]
    #[must_use]
    pub const fn new(opcode: u64) -> Self {
        Self(opcode)
    }
    #[inline(always)]
    #[must_use]
    pub fn dest(self) -> u32 {
        (self.0 & 0xFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn src_a(self) -> u32 {
        ((self.0 >> 8) & 0xFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn imm20(self) -> u32 {
        (((self.0 >> 37) & 0x80000) | ((self.0 >> 20) & 0x7FFFF)) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn pred(self) -> u32 {
        ((self.0 >> 16) & 0x7) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn pred_inv(self) -> bool {
        (self.0 & 0x80000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn write_cc(self) -> bool {
        (self.0 & 0x800000000000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn abs_b(self) -> bool {
        (self.0 & 0x2000000000000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn neg_a(self) -> bool {
        (self.0 & 0x1000000000000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn abs_a(self) -> bool {
        (self.0 & 0x400000000000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn neg_b(self) -> bool {
        (self.0 & 0x200000000000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn round_mode(self) -> super::operand_enums::RoundMode {
        unsafe { core::mem::transmute(((self.0 >> 39) & 0x3) as u8) }
    }
}

/// Decoded `InstDaddC` instruction.
#[derive(Clone, Copy)]
pub struct InstDaddC(u64);

impl InstDaddC {
    /// Creates a new decoder from a raw opcode word.
    #[inline(always)]
    #[must_use]
    pub const fn new(opcode: u64) -> Self {
        Self(opcode)
    }
    #[inline(always)]
    #[must_use]
    pub fn dest(self) -> u32 {
        (self.0 & 0xFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn src_a(self) -> u32 {
        ((self.0 >> 8) & 0xFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn cbuf_slot(self) -> u32 {
        ((self.0 >> 34) & 0x1F) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn cbuf_offset(self) -> u32 {
        ((self.0 >> 20) & 0x3FFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn pred(self) -> u32 {
        ((self.0 >> 16) & 0x7) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn pred_inv(self) -> bool {
        (self.0 & 0x80000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn write_cc(self) -> bool {
        (self.0 & 0x800000000000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn abs_b(self) -> bool {
        (self.0 & 0x2000000000000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn neg_a(self) -> bool {
        (self.0 & 0x1000000000000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn abs_a(self) -> bool {
        (self.0 & 0x400000000000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn neg_b(self) -> bool {
        (self.0 & 0x200000000000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn round_mode(self) -> super::operand_enums::RoundMode {
        unsafe { core::mem::transmute(((self.0 >> 39) & 0x3) as u8) }
    }
}

/// Decoded `InstDepbar` instruction.
#[derive(Clone, Copy)]
pub struct InstDepbar(u64);

impl InstDepbar {
    /// Creates a new decoder from a raw opcode word.
    #[inline(always)]
    #[must_use]
    pub const fn new(opcode: u64) -> Self {
        Self(opcode)
    }
    #[inline(always)]
    #[must_use]
    pub fn pred(self) -> u32 {
        ((self.0 >> 16) & 0x7) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn pred_inv(self) -> bool {
        (self.0 & 0x80000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn le(self) -> bool {
        (self.0 & 0x20000000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn sbid(self) -> u32 {
        ((self.0 >> 26) & 0x7) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn pend_cnt(self) -> u32 {
        ((self.0 >> 20) & 0x3F) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn imm6(self) -> u32 {
        (self.0 & 0x3F) as u32
    }
}

/// Decoded `InstDfmaR` instruction.
#[derive(Clone, Copy)]
pub struct InstDfmaR(u64);

impl InstDfmaR {
    /// Creates a new decoder from a raw opcode word.
    #[inline(always)]
    #[must_use]
    pub const fn new(opcode: u64) -> Self {
        Self(opcode)
    }
    #[inline(always)]
    #[must_use]
    pub fn dest(self) -> u32 {
        (self.0 & 0xFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn src_a(self) -> u32 {
        ((self.0 >> 8) & 0xFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn src_b(self) -> u32 {
        ((self.0 >> 20) & 0xFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn src_c(self) -> u32 {
        ((self.0 >> 39) & 0xFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn pred(self) -> u32 {
        ((self.0 >> 16) & 0x7) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn pred_inv(self) -> bool {
        (self.0 & 0x80000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn write_cc(self) -> bool {
        (self.0 & 0x800000000000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn round_mode(self) -> super::operand_enums::RoundMode {
        unsafe { core::mem::transmute(((self.0 >> 50) & 0x3) as u8) }
    }
    #[inline(always)]
    #[must_use]
    pub fn neg_c(self) -> bool {
        (self.0 & 0x2000000000000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn neg_a(self) -> bool {
        (self.0 & 0x1000000000000) != 0
    }
}

/// Decoded `InstDfmaI` instruction.
#[derive(Clone, Copy)]
pub struct InstDfmaI(u64);

impl InstDfmaI {
    /// Creates a new decoder from a raw opcode word.
    #[inline(always)]
    #[must_use]
    pub const fn new(opcode: u64) -> Self {
        Self(opcode)
    }
    #[inline(always)]
    #[must_use]
    pub fn dest(self) -> u32 {
        (self.0 & 0xFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn src_a(self) -> u32 {
        ((self.0 >> 8) & 0xFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn imm20(self) -> u32 {
        (((self.0 >> 37) & 0x80000) | ((self.0 >> 20) & 0x7FFFF)) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn src_c(self) -> u32 {
        ((self.0 >> 39) & 0xFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn pred(self) -> u32 {
        ((self.0 >> 16) & 0x7) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn pred_inv(self) -> bool {
        (self.0 & 0x80000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn write_cc(self) -> bool {
        (self.0 & 0x800000000000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn round_mode(self) -> super::operand_enums::RoundMode {
        unsafe { core::mem::transmute(((self.0 >> 50) & 0x3) as u8) }
    }
    #[inline(always)]
    #[must_use]
    pub fn neg_c(self) -> bool {
        (self.0 & 0x2000000000000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn neg_a(self) -> bool {
        (self.0 & 0x1000000000000) != 0
    }
}

/// Decoded `InstDfmaC` instruction.
#[derive(Clone, Copy)]
pub struct InstDfmaC(u64);

impl InstDfmaC {
    /// Creates a new decoder from a raw opcode word.
    #[inline(always)]
    #[must_use]
    pub const fn new(opcode: u64) -> Self {
        Self(opcode)
    }
    #[inline(always)]
    #[must_use]
    pub fn dest(self) -> u32 {
        (self.0 & 0xFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn src_a(self) -> u32 {
        ((self.0 >> 8) & 0xFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn cbuf_slot(self) -> u32 {
        ((self.0 >> 34) & 0x1F) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn cbuf_offset(self) -> u32 {
        ((self.0 >> 20) & 0x3FFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn src_c(self) -> u32 {
        ((self.0 >> 39) & 0xFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn pred(self) -> u32 {
        ((self.0 >> 16) & 0x7) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn pred_inv(self) -> bool {
        (self.0 & 0x80000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn write_cc(self) -> bool {
        (self.0 & 0x800000000000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn round_mode(self) -> super::operand_enums::RoundMode {
        unsafe { core::mem::transmute(((self.0 >> 50) & 0x3) as u8) }
    }
    #[inline(always)]
    #[must_use]
    pub fn neg_c(self) -> bool {
        (self.0 & 0x2000000000000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn neg_a(self) -> bool {
        (self.0 & 0x1000000000000) != 0
    }
}

/// Decoded `InstDfmaRc` instruction.
#[derive(Clone, Copy)]
pub struct InstDfmaRc(u64);

impl InstDfmaRc {
    /// Creates a new decoder from a raw opcode word.
    #[inline(always)]
    #[must_use]
    pub const fn new(opcode: u64) -> Self {
        Self(opcode)
    }
    #[inline(always)]
    #[must_use]
    pub fn dest(self) -> u32 {
        (self.0 & 0xFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn src_a(self) -> u32 {
        ((self.0 >> 8) & 0xFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn src_c(self) -> u32 {
        ((self.0 >> 39) & 0xFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn cbuf_slot(self) -> u32 {
        ((self.0 >> 34) & 0x1F) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn cbuf_offset(self) -> u32 {
        ((self.0 >> 20) & 0x3FFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn pred(self) -> u32 {
        ((self.0 >> 16) & 0x7) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn pred_inv(self) -> bool {
        (self.0 & 0x80000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn write_cc(self) -> bool {
        (self.0 & 0x800000000000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn round_mode(self) -> super::operand_enums::RoundMode {
        unsafe { core::mem::transmute(((self.0 >> 50) & 0x3) as u8) }
    }
    #[inline(always)]
    #[must_use]
    pub fn neg_c(self) -> bool {
        (self.0 & 0x2000000000000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn neg_a(self) -> bool {
        (self.0 & 0x1000000000000) != 0
    }
}

/// Decoded `InstDmnmxR` instruction.
#[derive(Clone, Copy)]
pub struct InstDmnmxR(u64);

impl InstDmnmxR {
    /// Creates a new decoder from a raw opcode word.
    #[inline(always)]
    #[must_use]
    pub const fn new(opcode: u64) -> Self {
        Self(opcode)
    }
    #[inline(always)]
    #[must_use]
    pub fn dest(self) -> u32 {
        (self.0 & 0xFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn src_a(self) -> u32 {
        ((self.0 >> 8) & 0xFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn src_b(self) -> u32 {
        ((self.0 >> 20) & 0xFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn pred(self) -> u32 {
        ((self.0 >> 16) & 0x7) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn pred_inv(self) -> bool {
        (self.0 & 0x80000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn write_cc(self) -> bool {
        (self.0 & 0x800000000000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn abs_b(self) -> bool {
        (self.0 & 0x2000000000000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn neg_a(self) -> bool {
        (self.0 & 0x1000000000000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn abs_a(self) -> bool {
        (self.0 & 0x400000000000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn neg_b(self) -> bool {
        (self.0 & 0x200000000000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn src_pred(self) -> u32 {
        ((self.0 >> 39) & 0x7) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn src_pred_inv(self) -> bool {
        (self.0 & 0x40000000000) != 0
    }
}

/// Decoded `InstDmnmxI` instruction.
#[derive(Clone, Copy)]
pub struct InstDmnmxI(u64);

impl InstDmnmxI {
    /// Creates a new decoder from a raw opcode word.
    #[inline(always)]
    #[must_use]
    pub const fn new(opcode: u64) -> Self {
        Self(opcode)
    }
    #[inline(always)]
    #[must_use]
    pub fn dest(self) -> u32 {
        (self.0 & 0xFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn src_a(self) -> u32 {
        ((self.0 >> 8) & 0xFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn imm20(self) -> u32 {
        (((self.0 >> 37) & 0x80000) | ((self.0 >> 20) & 0x7FFFF)) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn pred(self) -> u32 {
        ((self.0 >> 16) & 0x7) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn pred_inv(self) -> bool {
        (self.0 & 0x80000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn write_cc(self) -> bool {
        (self.0 & 0x800000000000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn abs_b(self) -> bool {
        (self.0 & 0x2000000000000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn neg_a(self) -> bool {
        (self.0 & 0x1000000000000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn abs_a(self) -> bool {
        (self.0 & 0x400000000000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn neg_b(self) -> bool {
        (self.0 & 0x200000000000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn src_pred(self) -> u32 {
        ((self.0 >> 39) & 0x7) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn src_pred_inv(self) -> bool {
        (self.0 & 0x40000000000) != 0
    }
}

/// Decoded `InstDmnmxC` instruction.
#[derive(Clone, Copy)]
pub struct InstDmnmxC(u64);

impl InstDmnmxC {
    /// Creates a new decoder from a raw opcode word.
    #[inline(always)]
    #[must_use]
    pub const fn new(opcode: u64) -> Self {
        Self(opcode)
    }
    #[inline(always)]
    #[must_use]
    pub fn dest(self) -> u32 {
        (self.0 & 0xFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn src_a(self) -> u32 {
        ((self.0 >> 8) & 0xFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn cbuf_slot(self) -> u32 {
        ((self.0 >> 34) & 0x1F) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn cbuf_offset(self) -> u32 {
        ((self.0 >> 20) & 0x3FFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn pred(self) -> u32 {
        ((self.0 >> 16) & 0x7) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn pred_inv(self) -> bool {
        (self.0 & 0x80000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn write_cc(self) -> bool {
        (self.0 & 0x800000000000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn abs_b(self) -> bool {
        (self.0 & 0x2000000000000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn neg_a(self) -> bool {
        (self.0 & 0x1000000000000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn abs_a(self) -> bool {
        (self.0 & 0x400000000000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn neg_b(self) -> bool {
        (self.0 & 0x200000000000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn src_pred(self) -> u32 {
        ((self.0 >> 39) & 0x7) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn src_pred_inv(self) -> bool {
        (self.0 & 0x40000000000) != 0
    }
}

/// Decoded `InstDmulR` instruction.
#[derive(Clone, Copy)]
pub struct InstDmulR(u64);

impl InstDmulR {
    /// Creates a new decoder from a raw opcode word.
    #[inline(always)]
    #[must_use]
    pub const fn new(opcode: u64) -> Self {
        Self(opcode)
    }
    #[inline(always)]
    #[must_use]
    pub fn dest(self) -> u32 {
        (self.0 & 0xFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn src_a(self) -> u32 {
        ((self.0 >> 8) & 0xFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn src_b(self) -> u32 {
        ((self.0 >> 20) & 0xFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn pred(self) -> u32 {
        ((self.0 >> 16) & 0x7) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn pred_inv(self) -> bool {
        (self.0 & 0x80000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn write_cc(self) -> bool {
        (self.0 & 0x800000000000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn round_mode(self) -> super::operand_enums::RoundMode {
        unsafe { core::mem::transmute(((self.0 >> 39) & 0x3) as u8) }
    }
    #[inline(always)]
    #[must_use]
    pub fn neg_a(self) -> bool {
        (self.0 & 0x1000000000000) != 0
    }
}

/// Decoded `InstDmulI` instruction.
#[derive(Clone, Copy)]
pub struct InstDmulI(u64);

impl InstDmulI {
    /// Creates a new decoder from a raw opcode word.
    #[inline(always)]
    #[must_use]
    pub const fn new(opcode: u64) -> Self {
        Self(opcode)
    }
    #[inline(always)]
    #[must_use]
    pub fn dest(self) -> u32 {
        (self.0 & 0xFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn src_a(self) -> u32 {
        ((self.0 >> 8) & 0xFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn imm20(self) -> u32 {
        (((self.0 >> 37) & 0x80000) | ((self.0 >> 20) & 0x7FFFF)) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn pred(self) -> u32 {
        ((self.0 >> 16) & 0x7) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn pred_inv(self) -> bool {
        (self.0 & 0x80000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn write_cc(self) -> bool {
        (self.0 & 0x800000000000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn round_mode(self) -> super::operand_enums::RoundMode {
        unsafe { core::mem::transmute(((self.0 >> 39) & 0x3) as u8) }
    }
    #[inline(always)]
    #[must_use]
    pub fn neg_a(self) -> bool {
        (self.0 & 0x1000000000000) != 0
    }
}

/// Decoded `InstDmulC` instruction.
#[derive(Clone, Copy)]
pub struct InstDmulC(u64);

impl InstDmulC {
    /// Creates a new decoder from a raw opcode word.
    #[inline(always)]
    #[must_use]
    pub const fn new(opcode: u64) -> Self {
        Self(opcode)
    }
    #[inline(always)]
    #[must_use]
    pub fn dest(self) -> u32 {
        (self.0 & 0xFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn src_a(self) -> u32 {
        ((self.0 >> 8) & 0xFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn cbuf_slot(self) -> u32 {
        ((self.0 >> 34) & 0x1F) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn cbuf_offset(self) -> u32 {
        ((self.0 >> 20) & 0x3FFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn pred(self) -> u32 {
        ((self.0 >> 16) & 0x7) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn pred_inv(self) -> bool {
        (self.0 & 0x80000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn write_cc(self) -> bool {
        (self.0 & 0x800000000000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn round_mode(self) -> super::operand_enums::RoundMode {
        unsafe { core::mem::transmute(((self.0 >> 39) & 0x3) as u8) }
    }
    #[inline(always)]
    #[must_use]
    pub fn neg_a(self) -> bool {
        (self.0 & 0x1000000000000) != 0
    }
}

/// Decoded `InstDsetR` instruction.
#[derive(Clone, Copy)]
pub struct InstDsetR(u64);

impl InstDsetR {
    /// Creates a new decoder from a raw opcode word.
    #[inline(always)]
    #[must_use]
    pub const fn new(opcode: u64) -> Self {
        Self(opcode)
    }
    #[inline(always)]
    #[must_use]
    pub fn dest(self) -> u32 {
        (self.0 & 0xFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn src_a(self) -> u32 {
        ((self.0 >> 8) & 0xFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn src_b(self) -> u32 {
        ((self.0 >> 20) & 0xFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn pred(self) -> u32 {
        ((self.0 >> 16) & 0x7) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn pred_inv(self) -> bool {
        (self.0 & 0x80000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn write_cc(self) -> bool {
        (self.0 & 0x800000000000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn abs_a(self) -> bool {
        (self.0 & 0x40000000000000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn neg_b(self) -> bool {
        (self.0 & 0x20000000000000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn b_val(self) -> bool {
        (self.0 & 0x10000000000000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn f_comp(self) -> super::operand_enums::FComp {
        unsafe { core::mem::transmute(((self.0 >> 48) & 0xF) as u8) }
    }
    #[inline(always)]
    #[must_use]
    pub fn bop(self) -> super::operand_enums::BoolOp {
        super::operand_enums::BoolOp::from(((self.0 >> 45) & 0x3) as u8)
    }
    #[inline(always)]
    #[must_use]
    pub fn abs_b(self) -> bool {
        (self.0 & 0x100000000000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn neg_a(self) -> bool {
        (self.0 & 0x80000000000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn src_pred(self) -> u32 {
        ((self.0 >> 39) & 0x7) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn src_pred_inv(self) -> bool {
        (self.0 & 0x40000000000) != 0
    }
}

/// Decoded `InstDsetI` instruction.
#[derive(Clone, Copy)]
pub struct InstDsetI(u64);

impl InstDsetI {
    /// Creates a new decoder from a raw opcode word.
    #[inline(always)]
    #[must_use]
    pub const fn new(opcode: u64) -> Self {
        Self(opcode)
    }
    #[inline(always)]
    #[must_use]
    pub fn dest(self) -> u32 {
        (self.0 & 0xFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn src_a(self) -> u32 {
        ((self.0 >> 8) & 0xFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn imm20(self) -> u32 {
        (((self.0 >> 37) & 0x80000) | ((self.0 >> 20) & 0x7FFFF)) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn pred(self) -> u32 {
        ((self.0 >> 16) & 0x7) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn pred_inv(self) -> bool {
        (self.0 & 0x80000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn write_cc(self) -> bool {
        (self.0 & 0x800000000000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn abs_a(self) -> bool {
        (self.0 & 0x40000000000000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn neg_b(self) -> bool {
        (self.0 & 0x20000000000000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn b_val(self) -> bool {
        (self.0 & 0x10000000000000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn f_comp(self) -> super::operand_enums::FComp {
        unsafe { core::mem::transmute(((self.0 >> 48) & 0xF) as u8) }
    }
    #[inline(always)]
    #[must_use]
    pub fn bop(self) -> super::operand_enums::BoolOp {
        super::operand_enums::BoolOp::from(((self.0 >> 45) & 0x3) as u8)
    }
    #[inline(always)]
    #[must_use]
    pub fn abs_b(self) -> bool {
        (self.0 & 0x100000000000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn neg_a(self) -> bool {
        (self.0 & 0x80000000000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn src_pred(self) -> u32 {
        ((self.0 >> 39) & 0x7) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn src_pred_inv(self) -> bool {
        (self.0 & 0x40000000000) != 0
    }
}

/// Decoded `InstDsetC` instruction.
#[derive(Clone, Copy)]
pub struct InstDsetC(u64);

impl InstDsetC {
    /// Creates a new decoder from a raw opcode word.
    #[inline(always)]
    #[must_use]
    pub const fn new(opcode: u64) -> Self {
        Self(opcode)
    }
    #[inline(always)]
    #[must_use]
    pub fn dest(self) -> u32 {
        (self.0 & 0xFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn src_a(self) -> u32 {
        ((self.0 >> 8) & 0xFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn cbuf_slot(self) -> u32 {
        ((self.0 >> 34) & 0x1F) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn cbuf_offset(self) -> u32 {
        ((self.0 >> 20) & 0x3FFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn pred(self) -> u32 {
        ((self.0 >> 16) & 0x7) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn pred_inv(self) -> bool {
        (self.0 & 0x80000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn write_cc(self) -> bool {
        (self.0 & 0x800000000000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn abs_a(self) -> bool {
        (self.0 & 0x40000000000000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn neg_b(self) -> bool {
        (self.0 & 0x20000000000000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn b_val(self) -> bool {
        (self.0 & 0x10000000000000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn f_comp(self) -> super::operand_enums::FComp {
        unsafe { core::mem::transmute(((self.0 >> 48) & 0xF) as u8) }
    }
    #[inline(always)]
    #[must_use]
    pub fn bop(self) -> super::operand_enums::BoolOp {
        super::operand_enums::BoolOp::from(((self.0 >> 45) & 0x3) as u8)
    }
    #[inline(always)]
    #[must_use]
    pub fn abs_b(self) -> bool {
        (self.0 & 0x100000000000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn neg_a(self) -> bool {
        (self.0 & 0x80000000000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn src_pred(self) -> u32 {
        ((self.0 >> 39) & 0x7) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn src_pred_inv(self) -> bool {
        (self.0 & 0x40000000000) != 0
    }
}

/// Decoded `InstDsetpR` instruction.
#[derive(Clone, Copy)]
pub struct InstDsetpR(u64);

impl InstDsetpR {
    /// Creates a new decoder from a raw opcode word.
    #[inline(always)]
    #[must_use]
    pub const fn new(opcode: u64) -> Self {
        Self(opcode)
    }
    #[inline(always)]
    #[must_use]
    pub fn src_a(self) -> u32 {
        ((self.0 >> 8) & 0xFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn src_b(self) -> u32 {
        ((self.0 >> 20) & 0xFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn pred(self) -> u32 {
        ((self.0 >> 16) & 0x7) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn pred_inv(self) -> bool {
        (self.0 & 0x80000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn f_comp(self) -> super::operand_enums::FComp {
        unsafe { core::mem::transmute(((self.0 >> 48) & 0xF) as u8) }
    }
    #[inline(always)]
    #[must_use]
    pub fn bop(self) -> super::operand_enums::BoolOp {
        super::operand_enums::BoolOp::from(((self.0 >> 45) & 0x3) as u8)
    }
    #[inline(always)]
    #[must_use]
    pub fn abs_b(self) -> bool {
        (self.0 & 0x100000000000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn neg_a(self) -> bool {
        (self.0 & 0x80000000000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn src_pred_inv(self) -> bool {
        (self.0 & 0x40000000000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn src_pred(self) -> u32 {
        ((self.0 >> 39) & 0x7) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn abs_a(self) -> bool {
        (self.0 & 0x80) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn neg_b(self) -> bool {
        (self.0 & 0x40) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn dest_pred(self) -> u32 {
        ((self.0 >> 3) & 0x7) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn dest_pred_inv(self) -> u32 {
        (self.0 & 0x7) as u32
    }
}

/// Decoded `InstDsetpI` instruction.
#[derive(Clone, Copy)]
pub struct InstDsetpI(u64);

impl InstDsetpI {
    /// Creates a new decoder from a raw opcode word.
    #[inline(always)]
    #[must_use]
    pub const fn new(opcode: u64) -> Self {
        Self(opcode)
    }
    #[inline(always)]
    #[must_use]
    pub fn src_a(self) -> u32 {
        ((self.0 >> 8) & 0xFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn imm20(self) -> u32 {
        (((self.0 >> 37) & 0x80000) | ((self.0 >> 20) & 0x7FFFF)) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn pred(self) -> u32 {
        ((self.0 >> 16) & 0x7) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn pred_inv(self) -> bool {
        (self.0 & 0x80000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn f_comp(self) -> super::operand_enums::FComp {
        unsafe { core::mem::transmute(((self.0 >> 48) & 0xF) as u8) }
    }
    #[inline(always)]
    #[must_use]
    pub fn bop(self) -> super::operand_enums::BoolOp {
        super::operand_enums::BoolOp::from(((self.0 >> 45) & 0x3) as u8)
    }
    #[inline(always)]
    #[must_use]
    pub fn abs_b(self) -> bool {
        (self.0 & 0x100000000000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn neg_a(self) -> bool {
        (self.0 & 0x80000000000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn src_pred_inv(self) -> bool {
        (self.0 & 0x40000000000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn src_pred(self) -> u32 {
        ((self.0 >> 39) & 0x7) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn abs_a(self) -> bool {
        (self.0 & 0x80) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn neg_b(self) -> bool {
        (self.0 & 0x40) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn dest_pred(self) -> u32 {
        ((self.0 >> 3) & 0x7) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn dest_pred_inv(self) -> u32 {
        (self.0 & 0x7) as u32
    }
}

/// Decoded `InstDsetpC` instruction.
#[derive(Clone, Copy)]
pub struct InstDsetpC(u64);

impl InstDsetpC {
    /// Creates a new decoder from a raw opcode word.
    #[inline(always)]
    #[must_use]
    pub const fn new(opcode: u64) -> Self {
        Self(opcode)
    }
    #[inline(always)]
    #[must_use]
    pub fn src_a(self) -> u32 {
        ((self.0 >> 8) & 0xFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn cbuf_slot(self) -> u32 {
        ((self.0 >> 34) & 0x1F) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn cbuf_offset(self) -> u32 {
        ((self.0 >> 20) & 0x3FFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn pred(self) -> u32 {
        ((self.0 >> 16) & 0x7) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn pred_inv(self) -> bool {
        (self.0 & 0x80000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn f_comp(self) -> super::operand_enums::FComp {
        unsafe { core::mem::transmute(((self.0 >> 48) & 0xF) as u8) }
    }
    #[inline(always)]
    #[must_use]
    pub fn bop(self) -> super::operand_enums::BoolOp {
        super::operand_enums::BoolOp::from(((self.0 >> 45) & 0x3) as u8)
    }
    #[inline(always)]
    #[must_use]
    pub fn abs_b(self) -> bool {
        (self.0 & 0x100000000000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn neg_a(self) -> bool {
        (self.0 & 0x80000000000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn src_pred_inv(self) -> bool {
        (self.0 & 0x40000000000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn src_pred(self) -> u32 {
        ((self.0 >> 39) & 0x7) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn abs_a(self) -> bool {
        (self.0 & 0x80) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn neg_b(self) -> bool {
        (self.0 & 0x40) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn dest_pred(self) -> u32 {
        ((self.0 >> 3) & 0x7) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn dest_pred_inv(self) -> u32 {
        (self.0 & 0x7) as u32
    }
}

/// Decoded `InstExit` instruction.
#[derive(Clone, Copy)]
pub struct InstExit(u64);

impl InstExit {
    /// Creates a new decoder from a raw opcode word.
    #[inline(always)]
    #[must_use]
    pub const fn new(opcode: u64) -> Self {
        Self(opcode)
    }
    #[inline(always)]
    #[must_use]
    pub fn pred(self) -> u32 {
        ((self.0 >> 16) & 0x7) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn pred_inv(self) -> bool {
        (self.0 & 0x80000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn ccc(self) -> super::operand_enums::Ccc {
        unsafe { core::mem::transmute((self.0 & 0x1F) as u8) }
    }
    #[inline(always)]
    #[must_use]
    pub fn keep_ref_cnt(self) -> bool {
        (self.0 & 0x20) != 0
    }
}

/// Decoded `InstF2fR` instruction.
#[derive(Clone, Copy)]
pub struct InstF2fR(u64);

impl InstF2fR {
    /// Creates a new decoder from a raw opcode word.
    #[inline(always)]
    #[must_use]
    pub const fn new(opcode: u64) -> Self {
        Self(opcode)
    }
    #[inline(always)]
    #[must_use]
    pub fn dest(self) -> u32 {
        (self.0 & 0xFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn src_b(self) -> u32 {
        ((self.0 >> 20) & 0xFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn pred(self) -> u32 {
        ((self.0 >> 16) & 0x7) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn pred_inv(self) -> bool {
        (self.0 & 0x80000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn write_cc(self) -> bool {
        (self.0 & 0x800000000000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn abs_b(self) -> bool {
        (self.0 & 0x2000000000000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn neg_b(self) -> bool {
        (self.0 & 0x200000000000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn ftz(self) -> bool {
        (self.0 & 0x100000000000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn dst_fmt(self) -> super::operand_enums::DstFmt {
        super::operand_enums::DstFmt::from(((self.0 >> 8) & 0x3) as u8)
    }
    #[inline(always)]
    #[must_use]
    pub fn src_fmt(self) -> super::operand_enums::DstFmt {
        super::operand_enums::DstFmt::from(((self.0 >> 10) & 0x3) as u8)
    }
    #[inline(always)]
    #[must_use]
    pub fn round_mode(self) -> super::operand_enums::IntegerRound {
        super::operand_enums::IntegerRound::from(
            (((self.0 >> 40) & 0x4) | ((self.0 >> 39) & 0x3)) as u8,
        )
    }
    #[inline(always)]
    #[must_use]
    pub fn sh(self) -> bool {
        (self.0 & 0x20000000000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn sat(self) -> bool {
        (self.0 & 0x4000000000000) != 0
    }
}

/// Decoded `InstF2fI` instruction.
#[derive(Clone, Copy)]
pub struct InstF2fI(u64);

impl InstF2fI {
    /// Creates a new decoder from a raw opcode word.
    #[inline(always)]
    #[must_use]
    pub const fn new(opcode: u64) -> Self {
        Self(opcode)
    }
    #[inline(always)]
    #[must_use]
    pub fn dest(self) -> u32 {
        (self.0 & 0xFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn imm20(self) -> u32 {
        (((self.0 >> 37) & 0x80000) | ((self.0 >> 20) & 0x7FFFF)) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn pred(self) -> u32 {
        ((self.0 >> 16) & 0x7) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn pred_inv(self) -> bool {
        (self.0 & 0x80000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn write_cc(self) -> bool {
        (self.0 & 0x800000000000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn abs_b(self) -> bool {
        (self.0 & 0x2000000000000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn neg_b(self) -> bool {
        (self.0 & 0x200000000000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn ftz(self) -> bool {
        (self.0 & 0x100000000000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn dst_fmt(self) -> super::operand_enums::DstFmt {
        super::operand_enums::DstFmt::from(((self.0 >> 8) & 0x3) as u8)
    }
    #[inline(always)]
    #[must_use]
    pub fn src_fmt(self) -> super::operand_enums::DstFmt {
        super::operand_enums::DstFmt::from(((self.0 >> 10) & 0x3) as u8)
    }
    #[inline(always)]
    #[must_use]
    pub fn round_mode(self) -> super::operand_enums::IntegerRound {
        super::operand_enums::IntegerRound::from(
            (((self.0 >> 40) & 0x4) | ((self.0 >> 39) & 0x3)) as u8,
        )
    }
    #[inline(always)]
    #[must_use]
    pub fn sh(self) -> bool {
        (self.0 & 0x20000000000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn sat(self) -> bool {
        (self.0 & 0x4000000000000) != 0
    }
}

/// Decoded `InstF2fC` instruction.
#[derive(Clone, Copy)]
pub struct InstF2fC(u64);

impl InstF2fC {
    /// Creates a new decoder from a raw opcode word.
    #[inline(always)]
    #[must_use]
    pub const fn new(opcode: u64) -> Self {
        Self(opcode)
    }
    #[inline(always)]
    #[must_use]
    pub fn dest(self) -> u32 {
        (self.0 & 0xFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn cbuf_slot(self) -> u32 {
        ((self.0 >> 34) & 0x1F) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn cbuf_offset(self) -> u32 {
        ((self.0 >> 20) & 0x3FFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn pred(self) -> u32 {
        ((self.0 >> 16) & 0x7) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn pred_inv(self) -> bool {
        (self.0 & 0x80000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn write_cc(self) -> bool {
        (self.0 & 0x800000000000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn abs_b(self) -> bool {
        (self.0 & 0x2000000000000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn neg_b(self) -> bool {
        (self.0 & 0x200000000000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn ftz(self) -> bool {
        (self.0 & 0x100000000000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn dst_fmt(self) -> super::operand_enums::DstFmt {
        super::operand_enums::DstFmt::from(((self.0 >> 8) & 0x3) as u8)
    }
    #[inline(always)]
    #[must_use]
    pub fn src_fmt(self) -> super::operand_enums::DstFmt {
        super::operand_enums::DstFmt::from(((self.0 >> 10) & 0x3) as u8)
    }
    #[inline(always)]
    #[must_use]
    pub fn round_mode(self) -> super::operand_enums::IntegerRound {
        super::operand_enums::IntegerRound::from(
            (((self.0 >> 40) & 0x4) | ((self.0 >> 39) & 0x3)) as u8,
        )
    }
    #[inline(always)]
    #[must_use]
    pub fn sh(self) -> bool {
        (self.0 & 0x20000000000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn sat(self) -> bool {
        (self.0 & 0x4000000000000) != 0
    }
}

/// Decoded `InstF2iR` instruction.
#[derive(Clone, Copy)]
pub struct InstF2iR(u64);

impl InstF2iR {
    /// Creates a new decoder from a raw opcode word.
    #[inline(always)]
    #[must_use]
    pub const fn new(opcode: u64) -> Self {
        Self(opcode)
    }
    #[inline(always)]
    #[must_use]
    pub fn dest(self) -> u32 {
        (self.0 & 0xFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn src_b(self) -> u32 {
        ((self.0 >> 20) & 0xFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn pred(self) -> u32 {
        ((self.0 >> 16) & 0x7) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn pred_inv(self) -> bool {
        (self.0 & 0x80000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn write_cc(self) -> bool {
        (self.0 & 0x800000000000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn abs_b(self) -> bool {
        (self.0 & 0x2000000000000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn neg_b(self) -> bool {
        (self.0 & 0x200000000000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn ftz(self) -> bool {
        (self.0 & 0x100000000000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn sh(self) -> bool {
        (self.0 & 0x20000000000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn i_dst_fmt(self) -> super::operand_enums::IDstFmt {
        super::operand_enums::IDstFmt::from((((self.0 >> 10) & 0x4) | ((self.0 >> 8) & 0x3)) as u8)
    }
    #[inline(always)]
    #[must_use]
    pub fn src_fmt(self) -> super::operand_enums::DstFmt {
        super::operand_enums::DstFmt::from(((self.0 >> 10) & 0x3) as u8)
    }
    #[inline(always)]
    #[must_use]
    pub fn round_mode(self) -> super::operand_enums::RoundMode2 {
        unsafe { core::mem::transmute(((self.0 >> 39) & 0x3) as u8) }
    }
}

/// Decoded `InstF2iI` instruction.
#[derive(Clone, Copy)]
pub struct InstF2iI(u64);

impl InstF2iI {
    /// Creates a new decoder from a raw opcode word.
    #[inline(always)]
    #[must_use]
    pub const fn new(opcode: u64) -> Self {
        Self(opcode)
    }
    #[inline(always)]
    #[must_use]
    pub fn dest(self) -> u32 {
        (self.0 & 0xFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn imm20(self) -> u32 {
        (((self.0 >> 37) & 0x80000) | ((self.0 >> 20) & 0x7FFFF)) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn pred(self) -> u32 {
        ((self.0 >> 16) & 0x7) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn pred_inv(self) -> bool {
        (self.0 & 0x80000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn write_cc(self) -> bool {
        (self.0 & 0x800000000000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn abs_b(self) -> bool {
        (self.0 & 0x2000000000000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn neg_b(self) -> bool {
        (self.0 & 0x200000000000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn ftz(self) -> bool {
        (self.0 & 0x100000000000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn sh(self) -> bool {
        (self.0 & 0x20000000000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn i_dst_fmt(self) -> super::operand_enums::IDstFmt {
        super::operand_enums::IDstFmt::from((((self.0 >> 10) & 0x4) | ((self.0 >> 8) & 0x3)) as u8)
    }
    #[inline(always)]
    #[must_use]
    pub fn src_fmt(self) -> super::operand_enums::DstFmt {
        super::operand_enums::DstFmt::from(((self.0 >> 10) & 0x3) as u8)
    }
    #[inline(always)]
    #[must_use]
    pub fn round_mode(self) -> super::operand_enums::RoundMode2 {
        unsafe { core::mem::transmute(((self.0 >> 39) & 0x3) as u8) }
    }
}

/// Decoded `InstF2iC` instruction.
#[derive(Clone, Copy)]
pub struct InstF2iC(u64);

impl InstF2iC {
    /// Creates a new decoder from a raw opcode word.
    #[inline(always)]
    #[must_use]
    pub const fn new(opcode: u64) -> Self {
        Self(opcode)
    }
    #[inline(always)]
    #[must_use]
    pub fn dest(self) -> u32 {
        (self.0 & 0xFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn cbuf_slot(self) -> u32 {
        ((self.0 >> 34) & 0x1F) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn cbuf_offset(self) -> u32 {
        ((self.0 >> 20) & 0x3FFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn pred(self) -> u32 {
        ((self.0 >> 16) & 0x7) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn pred_inv(self) -> bool {
        (self.0 & 0x80000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn write_cc(self) -> bool {
        (self.0 & 0x800000000000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn abs_b(self) -> bool {
        (self.0 & 0x2000000000000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn neg_b(self) -> bool {
        (self.0 & 0x200000000000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn ftz(self) -> bool {
        (self.0 & 0x100000000000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn sh(self) -> bool {
        (self.0 & 0x20000000000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn i_dst_fmt(self) -> super::operand_enums::IDstFmt {
        super::operand_enums::IDstFmt::from((((self.0 >> 10) & 0x4) | ((self.0 >> 8) & 0x3)) as u8)
    }
    #[inline(always)]
    #[must_use]
    pub fn src_fmt(self) -> super::operand_enums::DstFmt {
        super::operand_enums::DstFmt::from(((self.0 >> 10) & 0x3) as u8)
    }
    #[inline(always)]
    #[must_use]
    pub fn round_mode(self) -> super::operand_enums::RoundMode2 {
        unsafe { core::mem::transmute(((self.0 >> 39) & 0x3) as u8) }
    }
}

/// Decoded `InstFaddR` instruction.
#[derive(Clone, Copy)]
pub struct InstFaddR(u64);

impl InstFaddR {
    /// Creates a new decoder from a raw opcode word.
    #[inline(always)]
    #[must_use]
    pub const fn new(opcode: u64) -> Self {
        Self(opcode)
    }
    #[inline(always)]
    #[must_use]
    pub fn dest(self) -> u32 {
        (self.0 & 0xFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn src_a(self) -> u32 {
        ((self.0 >> 8) & 0xFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn src_b(self) -> u32 {
        ((self.0 >> 20) & 0xFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn pred(self) -> u32 {
        ((self.0 >> 16) & 0x7) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn pred_inv(self) -> bool {
        (self.0 & 0x80000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn write_cc(self) -> bool {
        (self.0 & 0x800000000000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn sat(self) -> bool {
        (self.0 & 0x4000000000000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn abs_b(self) -> bool {
        (self.0 & 0x2000000000000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn neg_a(self) -> bool {
        (self.0 & 0x1000000000000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn abs_a(self) -> bool {
        (self.0 & 0x400000000000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn neg_b(self) -> bool {
        (self.0 & 0x200000000000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn ftz(self) -> bool {
        (self.0 & 0x100000000000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn round_mode(self) -> super::operand_enums::RoundMode {
        unsafe { core::mem::transmute(((self.0 >> 39) & 0x3) as u8) }
    }
}

/// Decoded `InstFaddI` instruction.
#[derive(Clone, Copy)]
pub struct InstFaddI(u64);

impl InstFaddI {
    /// Creates a new decoder from a raw opcode word.
    #[inline(always)]
    #[must_use]
    pub const fn new(opcode: u64) -> Self {
        Self(opcode)
    }
    #[inline(always)]
    #[must_use]
    pub fn dest(self) -> u32 {
        (self.0 & 0xFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn src_a(self) -> u32 {
        ((self.0 >> 8) & 0xFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn imm20(self) -> u32 {
        (((self.0 >> 37) & 0x80000) | ((self.0 >> 20) & 0x7FFFF)) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn pred(self) -> u32 {
        ((self.0 >> 16) & 0x7) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn pred_inv(self) -> bool {
        (self.0 & 0x80000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn write_cc(self) -> bool {
        (self.0 & 0x800000000000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn sat(self) -> bool {
        (self.0 & 0x4000000000000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn abs_b(self) -> bool {
        (self.0 & 0x2000000000000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn neg_a(self) -> bool {
        (self.0 & 0x1000000000000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn abs_a(self) -> bool {
        (self.0 & 0x400000000000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn neg_b(self) -> bool {
        (self.0 & 0x200000000000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn ftz(self) -> bool {
        (self.0 & 0x100000000000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn round_mode(self) -> super::operand_enums::RoundMode {
        unsafe { core::mem::transmute(((self.0 >> 39) & 0x3) as u8) }
    }
}

/// Decoded `InstFaddC` instruction.
#[derive(Clone, Copy)]
pub struct InstFaddC(u64);

impl InstFaddC {
    /// Creates a new decoder from a raw opcode word.
    #[inline(always)]
    #[must_use]
    pub const fn new(opcode: u64) -> Self {
        Self(opcode)
    }
    #[inline(always)]
    #[must_use]
    pub fn dest(self) -> u32 {
        (self.0 & 0xFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn src_a(self) -> u32 {
        ((self.0 >> 8) & 0xFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn cbuf_slot(self) -> u32 {
        ((self.0 >> 34) & 0x1F) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn cbuf_offset(self) -> u32 {
        ((self.0 >> 20) & 0x3FFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn pred(self) -> u32 {
        ((self.0 >> 16) & 0x7) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn pred_inv(self) -> bool {
        (self.0 & 0x80000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn write_cc(self) -> bool {
        (self.0 & 0x800000000000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn sat(self) -> bool {
        (self.0 & 0x4000000000000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn abs_b(self) -> bool {
        (self.0 & 0x2000000000000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn neg_a(self) -> bool {
        (self.0 & 0x1000000000000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn abs_a(self) -> bool {
        (self.0 & 0x400000000000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn neg_b(self) -> bool {
        (self.0 & 0x200000000000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn ftz(self) -> bool {
        (self.0 & 0x100000000000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn round_mode(self) -> super::operand_enums::RoundMode {
        unsafe { core::mem::transmute(((self.0 >> 39) & 0x3) as u8) }
    }
}

/// Decoded `InstFadd32i` instruction.
#[derive(Clone, Copy)]
pub struct InstFadd32i(u64);

impl InstFadd32i {
    /// Creates a new decoder from a raw opcode word.
    #[inline(always)]
    #[must_use]
    pub const fn new(opcode: u64) -> Self {
        Self(opcode)
    }
    #[inline(always)]
    #[must_use]
    pub fn dest(self) -> u32 {
        (self.0 & 0xFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn src_a(self) -> u32 {
        ((self.0 >> 8) & 0xFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn pred(self) -> u32 {
        ((self.0 >> 16) & 0x7) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn pred_inv(self) -> bool {
        (self.0 & 0x80000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn write_cc(self) -> bool {
        (self.0 & 0x10000000000000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn imm32(self) -> u32 {
        (self.0 >> 20) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn abs_b(self) -> bool {
        (self.0 & 0x200000000000000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn neg_a(self) -> bool {
        (self.0 & 0x100000000000000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn ftz(self) -> bool {
        (self.0 & 0x80000000000000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn abs_a(self) -> bool {
        (self.0 & 0x40000000000000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn neg_b(self) -> bool {
        (self.0 & 0x20000000000000) != 0
    }
}

/// Decoded `InstFchkR` instruction.
#[derive(Clone, Copy)]
pub struct InstFchkR(u64);

impl InstFchkR {
    /// Creates a new decoder from a raw opcode word.
    #[inline(always)]
    #[must_use]
    pub const fn new(opcode: u64) -> Self {
        Self(opcode)
    }
    #[inline(always)]
    #[must_use]
    pub fn dest_pred(self) -> u32 {
        ((self.0 >> 3) & 0x7) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn src_a(self) -> u32 {
        ((self.0 >> 8) & 0xFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn src_b(self) -> u32 {
        ((self.0 >> 20) & 0xFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn pred(self) -> u32 {
        ((self.0 >> 16) & 0x7) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn pred_inv(self) -> bool {
        (self.0 & 0x80000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn abs_b(self) -> bool {
        (self.0 & 0x2000000000000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn neg_a(self) -> bool {
        (self.0 & 0x1000000000000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn abs_a(self) -> bool {
        (self.0 & 0x400000000000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn neg_b(self) -> bool {
        (self.0 & 0x200000000000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn chk_mode_f(self) -> super::operand_enums::ChkModeF {
        super::operand_enums::ChkModeF::from(((self.0 >> 39) & 0x3F) as u8)
    }
}

/// Decoded `InstFchkI` instruction.
#[derive(Clone, Copy)]
pub struct InstFchkI(u64);

impl InstFchkI {
    /// Creates a new decoder from a raw opcode word.
    #[inline(always)]
    #[must_use]
    pub const fn new(opcode: u64) -> Self {
        Self(opcode)
    }
    #[inline(always)]
    #[must_use]
    pub fn dest_pred(self) -> u32 {
        ((self.0 >> 3) & 0x7) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn src_a(self) -> u32 {
        ((self.0 >> 8) & 0xFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn imm20(self) -> u32 {
        (((self.0 >> 37) & 0x80000) | ((self.0 >> 20) & 0x7FFFF)) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn pred(self) -> u32 {
        ((self.0 >> 16) & 0x7) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn pred_inv(self) -> bool {
        (self.0 & 0x80000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn abs_b(self) -> bool {
        (self.0 & 0x2000000000000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn neg_a(self) -> bool {
        (self.0 & 0x1000000000000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn abs_a(self) -> bool {
        (self.0 & 0x400000000000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn neg_b(self) -> bool {
        (self.0 & 0x200000000000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn chk_mode_f(self) -> super::operand_enums::ChkModeF {
        super::operand_enums::ChkModeF::from(((self.0 >> 39) & 0x3F) as u8)
    }
}

/// Decoded `InstFchkC` instruction.
#[derive(Clone, Copy)]
pub struct InstFchkC(u64);

impl InstFchkC {
    /// Creates a new decoder from a raw opcode word.
    #[inline(always)]
    #[must_use]
    pub const fn new(opcode: u64) -> Self {
        Self(opcode)
    }
    #[inline(always)]
    #[must_use]
    pub fn dest_pred(self) -> u32 {
        ((self.0 >> 3) & 0x7) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn src_a(self) -> u32 {
        ((self.0 >> 8) & 0xFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn cbuf_slot(self) -> u32 {
        ((self.0 >> 34) & 0x1F) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn cbuf_offset(self) -> u32 {
        ((self.0 >> 20) & 0x3FFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn pred(self) -> u32 {
        ((self.0 >> 16) & 0x7) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn pred_inv(self) -> bool {
        (self.0 & 0x80000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn abs_b(self) -> bool {
        (self.0 & 0x2000000000000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn neg_a(self) -> bool {
        (self.0 & 0x1000000000000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn abs_a(self) -> bool {
        (self.0 & 0x400000000000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn neg_b(self) -> bool {
        (self.0 & 0x200000000000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn chk_mode_f(self) -> super::operand_enums::ChkModeF {
        super::operand_enums::ChkModeF::from(((self.0 >> 39) & 0x3F) as u8)
    }
}

/// Decoded `InstFcmpR` instruction.
#[derive(Clone, Copy)]
pub struct InstFcmpR(u64);

impl InstFcmpR {
    /// Creates a new decoder from a raw opcode word.
    #[inline(always)]
    #[must_use]
    pub const fn new(opcode: u64) -> Self {
        Self(opcode)
    }
    #[inline(always)]
    #[must_use]
    pub fn dest(self) -> u32 {
        (self.0 & 0xFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn src_a(self) -> u32 {
        ((self.0 >> 8) & 0xFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn src_b(self) -> u32 {
        ((self.0 >> 20) & 0xFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn src_c(self) -> u32 {
        ((self.0 >> 39) & 0xFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn pred(self) -> u32 {
        ((self.0 >> 16) & 0x7) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn pred_inv(self) -> bool {
        (self.0 & 0x80000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn f_comp(self) -> super::operand_enums::FComp {
        unsafe { core::mem::transmute(((self.0 >> 48) & 0xF) as u8) }
    }
    #[inline(always)]
    #[must_use]
    pub fn ftz(self) -> bool {
        (self.0 & 0x800000000000) != 0
    }
}

/// Decoded `InstFcmpI` instruction.
#[derive(Clone, Copy)]
pub struct InstFcmpI(u64);

impl InstFcmpI {
    /// Creates a new decoder from a raw opcode word.
    #[inline(always)]
    #[must_use]
    pub const fn new(opcode: u64) -> Self {
        Self(opcode)
    }
    #[inline(always)]
    #[must_use]
    pub fn dest(self) -> u32 {
        (self.0 & 0xFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn src_a(self) -> u32 {
        ((self.0 >> 8) & 0xFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn imm20(self) -> u32 {
        (((self.0 >> 37) & 0x80000) | ((self.0 >> 20) & 0x7FFFF)) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn src_c(self) -> u32 {
        ((self.0 >> 39) & 0xFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn pred(self) -> u32 {
        ((self.0 >> 16) & 0x7) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn pred_inv(self) -> bool {
        (self.0 & 0x80000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn f_comp(self) -> super::operand_enums::FComp {
        unsafe { core::mem::transmute(((self.0 >> 48) & 0xF) as u8) }
    }
    #[inline(always)]
    #[must_use]
    pub fn ftz(self) -> bool {
        (self.0 & 0x800000000000) != 0
    }
}

/// Decoded `InstFcmpC` instruction.
#[derive(Clone, Copy)]
pub struct InstFcmpC(u64);

impl InstFcmpC {
    /// Creates a new decoder from a raw opcode word.
    #[inline(always)]
    #[must_use]
    pub const fn new(opcode: u64) -> Self {
        Self(opcode)
    }
    #[inline(always)]
    #[must_use]
    pub fn dest(self) -> u32 {
        (self.0 & 0xFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn src_a(self) -> u32 {
        ((self.0 >> 8) & 0xFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn cbuf_slot(self) -> u32 {
        ((self.0 >> 34) & 0x1F) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn cbuf_offset(self) -> u32 {
        ((self.0 >> 20) & 0x3FFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn src_c(self) -> u32 {
        ((self.0 >> 39) & 0xFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn pred(self) -> u32 {
        ((self.0 >> 16) & 0x7) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn pred_inv(self) -> bool {
        (self.0 & 0x80000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn f_comp(self) -> super::operand_enums::FComp {
        unsafe { core::mem::transmute(((self.0 >> 48) & 0xF) as u8) }
    }
    #[inline(always)]
    #[must_use]
    pub fn ftz(self) -> bool {
        (self.0 & 0x800000000000) != 0
    }
}

/// Decoded `InstFcmpRc` instruction.
#[derive(Clone, Copy)]
pub struct InstFcmpRc(u64);

impl InstFcmpRc {
    /// Creates a new decoder from a raw opcode word.
    #[inline(always)]
    #[must_use]
    pub const fn new(opcode: u64) -> Self {
        Self(opcode)
    }
    #[inline(always)]
    #[must_use]
    pub fn dest(self) -> u32 {
        (self.0 & 0xFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn src_a(self) -> u32 {
        ((self.0 >> 8) & 0xFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn src_c(self) -> u32 {
        ((self.0 >> 39) & 0xFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn cbuf_slot(self) -> u32 {
        ((self.0 >> 34) & 0x1F) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn cbuf_offset(self) -> u32 {
        ((self.0 >> 20) & 0x3FFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn pred(self) -> u32 {
        ((self.0 >> 16) & 0x7) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn pred_inv(self) -> bool {
        (self.0 & 0x80000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn f_comp(self) -> super::operand_enums::FComp {
        unsafe { core::mem::transmute(((self.0 >> 48) & 0xF) as u8) }
    }
    #[inline(always)]
    #[must_use]
    pub fn ftz(self) -> bool {
        (self.0 & 0x800000000000) != 0
    }
}

/// Decoded `InstFfmaR` instruction.
#[derive(Clone, Copy)]
pub struct InstFfmaR(u64);

impl InstFfmaR {
    /// Creates a new decoder from a raw opcode word.
    #[inline(always)]
    #[must_use]
    pub const fn new(opcode: u64) -> Self {
        Self(opcode)
    }
    #[inline(always)]
    #[must_use]
    pub fn dest(self) -> u32 {
        (self.0 & 0xFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn src_a(self) -> u32 {
        ((self.0 >> 8) & 0xFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn src_b(self) -> u32 {
        ((self.0 >> 20) & 0xFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn src_c(self) -> u32 {
        ((self.0 >> 39) & 0xFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn pred(self) -> u32 {
        ((self.0 >> 16) & 0x7) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn pred_inv(self) -> bool {
        (self.0 & 0x80000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn write_cc(self) -> bool {
        (self.0 & 0x800000000000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn neg_a(self) -> bool {
        (self.0 & 0x1000000000000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn neg_c(self) -> bool {
        (self.0 & 0x2000000000000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn sat(self) -> bool {
        (self.0 & 0x4000000000000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn round_mode(self) -> super::operand_enums::RoundMode {
        unsafe { core::mem::transmute(((self.0 >> 51) & 0x3) as u8) }
    }
    #[inline(always)]
    #[must_use]
    pub fn fmz(self) -> super::operand_enums::FmzMode {
        super::operand_enums::FmzMode::from(((self.0 >> 53) & 0x3) as u8)
    }
}

/// Decoded `InstFfmaI` instruction.
#[derive(Clone, Copy)]
pub struct InstFfmaI(u64);

impl InstFfmaI {
    /// Creates a new decoder from a raw opcode word.
    #[inline(always)]
    #[must_use]
    pub const fn new(opcode: u64) -> Self {
        Self(opcode)
    }
    #[inline(always)]
    #[must_use]
    pub fn dest(self) -> u32 {
        (self.0 & 0xFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn src_a(self) -> u32 {
        ((self.0 >> 8) & 0xFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn imm20(self) -> u32 {
        (((self.0 >> 37) & 0x80000) | ((self.0 >> 20) & 0x7FFFF)) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn src_c(self) -> u32 {
        ((self.0 >> 39) & 0xFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn pred(self) -> u32 {
        ((self.0 >> 16) & 0x7) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn pred_inv(self) -> bool {
        (self.0 & 0x80000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn write_cc(self) -> bool {
        (self.0 & 0x800000000000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn neg_a(self) -> bool {
        (self.0 & 0x1000000000000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn neg_c(self) -> bool {
        (self.0 & 0x2000000000000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn sat(self) -> bool {
        (self.0 & 0x4000000000000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn round_mode(self) -> super::operand_enums::RoundMode {
        unsafe { core::mem::transmute(((self.0 >> 51) & 0x3) as u8) }
    }
    #[inline(always)]
    #[must_use]
    pub fn fmz(self) -> super::operand_enums::FmzMode {
        super::operand_enums::FmzMode::from(((self.0 >> 53) & 0x3) as u8)
    }
}

/// Decoded `InstFfmaC` instruction.
#[derive(Clone, Copy)]
pub struct InstFfmaC(u64);

impl InstFfmaC {
    /// Creates a new decoder from a raw opcode word.
    #[inline(always)]
    #[must_use]
    pub const fn new(opcode: u64) -> Self {
        Self(opcode)
    }
    #[inline(always)]
    #[must_use]
    pub fn dest(self) -> u32 {
        (self.0 & 0xFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn src_a(self) -> u32 {
        ((self.0 >> 8) & 0xFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn cbuf_slot(self) -> u32 {
        ((self.0 >> 34) & 0x1F) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn cbuf_offset(self) -> u32 {
        ((self.0 >> 20) & 0x3FFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn src_c(self) -> u32 {
        ((self.0 >> 39) & 0xFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn pred(self) -> u32 {
        ((self.0 >> 16) & 0x7) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn pred_inv(self) -> bool {
        (self.0 & 0x80000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn write_cc(self) -> bool {
        (self.0 & 0x800000000000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn neg_a(self) -> bool {
        (self.0 & 0x1000000000000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn neg_c(self) -> bool {
        (self.0 & 0x2000000000000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn sat(self) -> bool {
        (self.0 & 0x4000000000000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn round_mode(self) -> super::operand_enums::RoundMode {
        unsafe { core::mem::transmute(((self.0 >> 51) & 0x3) as u8) }
    }
    #[inline(always)]
    #[must_use]
    pub fn fmz(self) -> super::operand_enums::FmzMode {
        super::operand_enums::FmzMode::from(((self.0 >> 53) & 0x3) as u8)
    }
}

/// Decoded `InstFfmaRc` instruction.
#[derive(Clone, Copy)]
pub struct InstFfmaRc(u64);

impl InstFfmaRc {
    /// Creates a new decoder from a raw opcode word.
    #[inline(always)]
    #[must_use]
    pub const fn new(opcode: u64) -> Self {
        Self(opcode)
    }
    #[inline(always)]
    #[must_use]
    pub fn dest(self) -> u32 {
        (self.0 & 0xFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn src_a(self) -> u32 {
        ((self.0 >> 8) & 0xFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn src_c(self) -> u32 {
        ((self.0 >> 39) & 0xFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn cbuf_slot(self) -> u32 {
        ((self.0 >> 34) & 0x1F) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn cbuf_offset(self) -> u32 {
        ((self.0 >> 20) & 0x3FFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn pred(self) -> u32 {
        ((self.0 >> 16) & 0x7) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn pred_inv(self) -> bool {
        (self.0 & 0x80000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn write_cc(self) -> bool {
        (self.0 & 0x800000000000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn neg_a(self) -> bool {
        (self.0 & 0x1000000000000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn neg_c(self) -> bool {
        (self.0 & 0x2000000000000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn sat(self) -> bool {
        (self.0 & 0x4000000000000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn round_mode(self) -> super::operand_enums::RoundMode {
        unsafe { core::mem::transmute(((self.0 >> 51) & 0x3) as u8) }
    }
    #[inline(always)]
    #[must_use]
    pub fn fmz(self) -> super::operand_enums::FmzMode {
        super::operand_enums::FmzMode::from(((self.0 >> 53) & 0x3) as u8)
    }
}

/// Decoded `InstFfma32i` instruction.
#[derive(Clone, Copy)]
pub struct InstFfma32i(u64);

impl InstFfma32i {
    /// Creates a new decoder from a raw opcode word.
    #[inline(always)]
    #[must_use]
    pub const fn new(opcode: u64) -> Self {
        Self(opcode)
    }
    #[inline(always)]
    #[must_use]
    pub fn dest(self) -> u32 {
        (self.0 & 0xFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn src_a(self) -> u32 {
        ((self.0 >> 8) & 0xFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn imm32(self) -> u32 {
        (self.0 >> 20) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn pred(self) -> u32 {
        ((self.0 >> 16) & 0x7) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn pred_inv(self) -> bool {
        (self.0 & 0x80000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn neg_c(self) -> bool {
        (self.0 & 0x200000000000000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn neg_a(self) -> bool {
        (self.0 & 0x100000000000000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn sat(self) -> bool {
        (self.0 & 0x80000000000000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn write_cc(self) -> bool {
        (self.0 & 0x10000000000000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn fmz(self) -> super::operand_enums::FmzMode {
        super::operand_enums::FmzMode::from(((self.0 >> 53) & 0x3) as u8)
    }
}

/// Decoded `InstFloR` instruction.
#[derive(Clone, Copy)]
pub struct InstFloR(u64);

impl InstFloR {
    /// Creates a new decoder from a raw opcode word.
    #[inline(always)]
    #[must_use]
    pub const fn new(opcode: u64) -> Self {
        Self(opcode)
    }
    #[inline(always)]
    #[must_use]
    pub fn dest(self) -> u32 {
        (self.0 & 0xFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn src_b(self) -> u32 {
        ((self.0 >> 20) & 0xFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn pred(self) -> u32 {
        ((self.0 >> 16) & 0x7) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn pred_inv(self) -> bool {
        (self.0 & 0x80000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn write_cc(self) -> bool {
        (self.0 & 0x800000000000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn signed(self) -> bool {
        (self.0 & 0x1000000000000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn sh(self) -> bool {
        (self.0 & 0x20000000000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn neg_b(self) -> bool {
        (self.0 & 0x10000000000) != 0
    }
}

/// Decoded `InstFloI` instruction.
#[derive(Clone, Copy)]
pub struct InstFloI(u64);

impl InstFloI {
    /// Creates a new decoder from a raw opcode word.
    #[inline(always)]
    #[must_use]
    pub const fn new(opcode: u64) -> Self {
        Self(opcode)
    }
    #[inline(always)]
    #[must_use]
    pub fn dest(self) -> u32 {
        (self.0 & 0xFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn imm20(self) -> u32 {
        (((self.0 >> 37) & 0x80000) | ((self.0 >> 20) & 0x7FFFF)) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn pred(self) -> u32 {
        ((self.0 >> 16) & 0x7) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn pred_inv(self) -> bool {
        (self.0 & 0x80000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn write_cc(self) -> bool {
        (self.0 & 0x800000000000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn signed(self) -> bool {
        (self.0 & 0x1000000000000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn sh(self) -> bool {
        (self.0 & 0x20000000000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn neg_b(self) -> bool {
        (self.0 & 0x10000000000) != 0
    }
}

/// Decoded `InstFloC` instruction.
#[derive(Clone, Copy)]
pub struct InstFloC(u64);

impl InstFloC {
    /// Creates a new decoder from a raw opcode word.
    #[inline(always)]
    #[must_use]
    pub const fn new(opcode: u64) -> Self {
        Self(opcode)
    }
    #[inline(always)]
    #[must_use]
    pub fn dest(self) -> u32 {
        (self.0 & 0xFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn cbuf_slot(self) -> u32 {
        ((self.0 >> 34) & 0x1F) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn cbuf_offset(self) -> u32 {
        ((self.0 >> 20) & 0x3FFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn pred(self) -> u32 {
        ((self.0 >> 16) & 0x7) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn pred_inv(self) -> bool {
        (self.0 & 0x80000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn write_cc(self) -> bool {
        (self.0 & 0x800000000000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn signed(self) -> bool {
        (self.0 & 0x1000000000000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn sh(self) -> bool {
        (self.0 & 0x20000000000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn neg_b(self) -> bool {
        (self.0 & 0x10000000000) != 0
    }
}

/// Decoded `InstFmnmxR` instruction.
#[derive(Clone, Copy)]
pub struct InstFmnmxR(u64);

impl InstFmnmxR {
    /// Creates a new decoder from a raw opcode word.
    #[inline(always)]
    #[must_use]
    pub const fn new(opcode: u64) -> Self {
        Self(opcode)
    }
    #[inline(always)]
    #[must_use]
    pub fn dest(self) -> u32 {
        (self.0 & 0xFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn src_a(self) -> u32 {
        ((self.0 >> 8) & 0xFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn src_b(self) -> u32 {
        ((self.0 >> 20) & 0xFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn pred(self) -> u32 {
        ((self.0 >> 16) & 0x7) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn pred_inv(self) -> bool {
        (self.0 & 0x80000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn write_cc(self) -> bool {
        (self.0 & 0x800000000000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn abs_b(self) -> bool {
        (self.0 & 0x2000000000000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn neg_a(self) -> bool {
        (self.0 & 0x1000000000000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn abs_a(self) -> bool {
        (self.0 & 0x400000000000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn neg_b(self) -> bool {
        (self.0 & 0x200000000000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn ftz(self) -> bool {
        (self.0 & 0x100000000000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn src_pred(self) -> u32 {
        ((self.0 >> 39) & 0x7) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn src_pred_inv(self) -> bool {
        (self.0 & 0x40000000000) != 0
    }
}

/// Decoded `InstFmnmxI` instruction.
#[derive(Clone, Copy)]
pub struct InstFmnmxI(u64);

impl InstFmnmxI {
    /// Creates a new decoder from a raw opcode word.
    #[inline(always)]
    #[must_use]
    pub const fn new(opcode: u64) -> Self {
        Self(opcode)
    }
    #[inline(always)]
    #[must_use]
    pub fn dest(self) -> u32 {
        (self.0 & 0xFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn src_a(self) -> u32 {
        ((self.0 >> 8) & 0xFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn imm20(self) -> u32 {
        (((self.0 >> 37) & 0x80000) | ((self.0 >> 20) & 0x7FFFF)) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn pred(self) -> u32 {
        ((self.0 >> 16) & 0x7) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn pred_inv(self) -> bool {
        (self.0 & 0x80000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn write_cc(self) -> bool {
        (self.0 & 0x800000000000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn abs_b(self) -> bool {
        (self.0 & 0x2000000000000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn neg_a(self) -> bool {
        (self.0 & 0x1000000000000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn abs_a(self) -> bool {
        (self.0 & 0x400000000000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn neg_b(self) -> bool {
        (self.0 & 0x200000000000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn ftz(self) -> bool {
        (self.0 & 0x100000000000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn src_pred(self) -> u32 {
        ((self.0 >> 39) & 0x7) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn src_pred_inv(self) -> bool {
        (self.0 & 0x40000000000) != 0
    }
}

/// Decoded `InstFmnmxC` instruction.
#[derive(Clone, Copy)]
pub struct InstFmnmxC(u64);

impl InstFmnmxC {
    /// Creates a new decoder from a raw opcode word.
    #[inline(always)]
    #[must_use]
    pub const fn new(opcode: u64) -> Self {
        Self(opcode)
    }
    #[inline(always)]
    #[must_use]
    pub fn dest(self) -> u32 {
        (self.0 & 0xFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn src_a(self) -> u32 {
        ((self.0 >> 8) & 0xFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn cbuf_slot(self) -> u32 {
        ((self.0 >> 34) & 0x1F) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn cbuf_offset(self) -> u32 {
        ((self.0 >> 20) & 0x3FFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn pred(self) -> u32 {
        ((self.0 >> 16) & 0x7) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn pred_inv(self) -> bool {
        (self.0 & 0x80000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn write_cc(self) -> bool {
        (self.0 & 0x800000000000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn abs_b(self) -> bool {
        (self.0 & 0x2000000000000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn neg_a(self) -> bool {
        (self.0 & 0x1000000000000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn abs_a(self) -> bool {
        (self.0 & 0x400000000000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn neg_b(self) -> bool {
        (self.0 & 0x200000000000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn ftz(self) -> bool {
        (self.0 & 0x100000000000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn src_pred(self) -> u32 {
        ((self.0 >> 39) & 0x7) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn src_pred_inv(self) -> bool {
        (self.0 & 0x40000000000) != 0
    }
}

/// Decoded `InstFmulR` instruction.
#[derive(Clone, Copy)]
pub struct InstFmulR(u64);

impl InstFmulR {
    /// Creates a new decoder from a raw opcode word.
    #[inline(always)]
    #[must_use]
    pub const fn new(opcode: u64) -> Self {
        Self(opcode)
    }
    #[inline(always)]
    #[must_use]
    pub fn dest(self) -> u32 {
        (self.0 & 0xFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn src_a(self) -> u32 {
        ((self.0 >> 8) & 0xFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn src_b(self) -> u32 {
        ((self.0 >> 20) & 0xFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn pred(self) -> u32 {
        ((self.0 >> 16) & 0x7) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn pred_inv(self) -> bool {
        (self.0 & 0x80000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn write_cc(self) -> bool {
        (self.0 & 0x800000000000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn round_mode(self) -> super::operand_enums::RoundMode {
        unsafe { core::mem::transmute(((self.0 >> 39) & 0x3) as u8) }
    }
    #[inline(always)]
    #[must_use]
    pub fn fmz(self) -> super::operand_enums::FmzMode {
        super::operand_enums::FmzMode::from(((self.0 >> 44) & 0x3) as u8)
    }
    #[inline(always)]
    #[must_use]
    pub fn scale(self) -> super::operand_enums::MultiplyScale {
        super::operand_enums::MultiplyScale::from(((self.0 >> 41) & 0x7) as u8)
    }
    #[inline(always)]
    #[must_use]
    pub fn neg_a(self) -> bool {
        (self.0 & 0x1000000000000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn sat(self) -> bool {
        (self.0 & 0x4000000000000) != 0
    }
}

/// Decoded `InstFmulI` instruction.
#[derive(Clone, Copy)]
pub struct InstFmulI(u64);

impl InstFmulI {
    /// Creates a new decoder from a raw opcode word.
    #[inline(always)]
    #[must_use]
    pub const fn new(opcode: u64) -> Self {
        Self(opcode)
    }
    #[inline(always)]
    #[must_use]
    pub fn dest(self) -> u32 {
        (self.0 & 0xFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn src_a(self) -> u32 {
        ((self.0 >> 8) & 0xFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn imm20(self) -> u32 {
        (((self.0 >> 37) & 0x80000) | ((self.0 >> 20) & 0x7FFFF)) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn pred(self) -> u32 {
        ((self.0 >> 16) & 0x7) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn pred_inv(self) -> bool {
        (self.0 & 0x80000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn write_cc(self) -> bool {
        (self.0 & 0x800000000000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn round_mode(self) -> super::operand_enums::RoundMode {
        unsafe { core::mem::transmute(((self.0 >> 39) & 0x3) as u8) }
    }
    #[inline(always)]
    #[must_use]
    pub fn fmz(self) -> super::operand_enums::FmzMode {
        super::operand_enums::FmzMode::from(((self.0 >> 44) & 0x3) as u8)
    }
    #[inline(always)]
    #[must_use]
    pub fn scale(self) -> super::operand_enums::MultiplyScale {
        super::operand_enums::MultiplyScale::from(((self.0 >> 41) & 0x7) as u8)
    }
    #[inline(always)]
    #[must_use]
    pub fn neg_a(self) -> bool {
        (self.0 & 0x1000000000000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn sat(self) -> bool {
        (self.0 & 0x4000000000000) != 0
    }
}

/// Decoded `InstFmulC` instruction.
#[derive(Clone, Copy)]
pub struct InstFmulC(u64);

impl InstFmulC {
    /// Creates a new decoder from a raw opcode word.
    #[inline(always)]
    #[must_use]
    pub const fn new(opcode: u64) -> Self {
        Self(opcode)
    }
    #[inline(always)]
    #[must_use]
    pub fn dest(self) -> u32 {
        (self.0 & 0xFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn src_a(self) -> u32 {
        ((self.0 >> 8) & 0xFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn cbuf_slot(self) -> u32 {
        ((self.0 >> 34) & 0x1F) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn cbuf_offset(self) -> u32 {
        ((self.0 >> 20) & 0x3FFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn pred(self) -> u32 {
        ((self.0 >> 16) & 0x7) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn pred_inv(self) -> bool {
        (self.0 & 0x80000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn write_cc(self) -> bool {
        (self.0 & 0x800000000000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn round_mode(self) -> super::operand_enums::RoundMode {
        unsafe { core::mem::transmute(((self.0 >> 39) & 0x3) as u8) }
    }
    #[inline(always)]
    #[must_use]
    pub fn fmz(self) -> super::operand_enums::FmzMode {
        super::operand_enums::FmzMode::from(((self.0 >> 44) & 0x3) as u8)
    }
    #[inline(always)]
    #[must_use]
    pub fn scale(self) -> super::operand_enums::MultiplyScale {
        super::operand_enums::MultiplyScale::from(((self.0 >> 41) & 0x7) as u8)
    }
    #[inline(always)]
    #[must_use]
    pub fn neg_a(self) -> bool {
        (self.0 & 0x1000000000000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn sat(self) -> bool {
        (self.0 & 0x4000000000000) != 0
    }
}

/// Decoded `InstFmul32i` instruction.
#[derive(Clone, Copy)]
pub struct InstFmul32i(u64);

impl InstFmul32i {
    /// Creates a new decoder from a raw opcode word.
    #[inline(always)]
    #[must_use]
    pub const fn new(opcode: u64) -> Self {
        Self(opcode)
    }
    #[inline(always)]
    #[must_use]
    pub fn dest(self) -> u32 {
        (self.0 & 0xFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn src_a(self) -> u32 {
        ((self.0 >> 8) & 0xFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn pred(self) -> u32 {
        ((self.0 >> 16) & 0x7) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn pred_inv(self) -> bool {
        (self.0 & 0x80000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn imm32(self) -> u32 {
        (self.0 >> 20) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn sat(self) -> bool {
        (self.0 & 0x80000000000000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn fmz(self) -> super::operand_enums::FmzMode {
        super::operand_enums::FmzMode::from(((self.0 >> 53) & 0x3) as u8)
    }
    #[inline(always)]
    #[must_use]
    pub fn write_cc(self) -> bool {
        (self.0 & 0x10000000000000) != 0
    }
}

/// Decoded `InstFsetR` instruction.
#[derive(Clone, Copy)]
pub struct InstFsetR(u64);

impl InstFsetR {
    /// Creates a new decoder from a raw opcode word.
    #[inline(always)]
    #[must_use]
    pub const fn new(opcode: u64) -> Self {
        Self(opcode)
    }
    #[inline(always)]
    #[must_use]
    pub fn dest(self) -> u32 {
        (self.0 & 0xFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn src_a(self) -> u32 {
        ((self.0 >> 8) & 0xFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn src_b(self) -> u32 {
        ((self.0 >> 20) & 0xFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn pred(self) -> u32 {
        ((self.0 >> 16) & 0x7) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn pred_inv(self) -> bool {
        (self.0 & 0x80000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn write_cc(self) -> bool {
        (self.0 & 0x800000000000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn neg_a(self) -> bool {
        (self.0 & 0x80000000000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn neg_b(self) -> bool {
        (self.0 & 0x20000000000000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn abs_a(self) -> bool {
        (self.0 & 0x40000000000000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn abs_b(self) -> bool {
        (self.0 & 0x100000000000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn f_comp(self) -> super::operand_enums::FComp {
        unsafe { core::mem::transmute(((self.0 >> 48) & 0xF) as u8) }
    }
    #[inline(always)]
    #[must_use]
    pub fn src_pred(self) -> u32 {
        ((self.0 >> 39) & 0x7) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn src_pred_inv(self) -> bool {
        (self.0 & 0x40000000000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn bop(self) -> super::operand_enums::BoolOp {
        super::operand_enums::BoolOp::from(((self.0 >> 45) & 0x3) as u8)
    }
    #[inline(always)]
    #[must_use]
    pub fn ftz(self) -> bool {
        (self.0 & 0x80000000000000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn b_val(self) -> bool {
        (self.0 & 0x10000000000000) != 0
    }
}

/// Decoded `InstFsetC` instruction.
#[derive(Clone, Copy)]
pub struct InstFsetC(u64);

impl InstFsetC {
    /// Creates a new decoder from a raw opcode word.
    #[inline(always)]
    #[must_use]
    pub const fn new(opcode: u64) -> Self {
        Self(opcode)
    }
    #[inline(always)]
    #[must_use]
    pub fn dest(self) -> u32 {
        (self.0 & 0xFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn src_a(self) -> u32 {
        ((self.0 >> 8) & 0xFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn cbuf_slot(self) -> u32 {
        ((self.0 >> 34) & 0x1F) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn cbuf_offset(self) -> u32 {
        ((self.0 >> 20) & 0x3FFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn pred(self) -> u32 {
        ((self.0 >> 16) & 0x7) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn pred_inv(self) -> bool {
        (self.0 & 0x80000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn write_cc(self) -> bool {
        (self.0 & 0x800000000000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn neg_a(self) -> bool {
        (self.0 & 0x80000000000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn neg_b(self) -> bool {
        (self.0 & 0x20000000000000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn abs_a(self) -> bool {
        (self.0 & 0x40000000000000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn abs_b(self) -> bool {
        (self.0 & 0x100000000000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn f_comp(self) -> super::operand_enums::FComp {
        unsafe { core::mem::transmute(((self.0 >> 48) & 0xF) as u8) }
    }
    #[inline(always)]
    #[must_use]
    pub fn src_pred(self) -> u32 {
        ((self.0 >> 39) & 0x7) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn src_pred_inv(self) -> bool {
        (self.0 & 0x40000000000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn bop(self) -> super::operand_enums::BoolOp {
        super::operand_enums::BoolOp::from(((self.0 >> 45) & 0x3) as u8)
    }
    #[inline(always)]
    #[must_use]
    pub fn ftz(self) -> bool {
        (self.0 & 0x80000000000000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn b_val(self) -> bool {
        (self.0 & 0x10000000000000) != 0
    }
}

/// Decoded `InstFsetI` instruction.
#[derive(Clone, Copy)]
pub struct InstFsetI(u64);

impl InstFsetI {
    /// Creates a new decoder from a raw opcode word.
    #[inline(always)]
    #[must_use]
    pub const fn new(opcode: u64) -> Self {
        Self(opcode)
    }
    #[inline(always)]
    #[must_use]
    pub fn dest(self) -> u32 {
        (self.0 & 0xFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn src_a(self) -> u32 {
        ((self.0 >> 8) & 0xFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn imm20(self) -> u32 {
        (((self.0 >> 37) & 0x80000) | ((self.0 >> 20) & 0x7FFFF)) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn pred(self) -> u32 {
        ((self.0 >> 16) & 0x7) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn pred_inv(self) -> bool {
        (self.0 & 0x80000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn write_cc(self) -> bool {
        (self.0 & 0x800000000000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn neg_a(self) -> bool {
        (self.0 & 0x80000000000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn neg_b(self) -> bool {
        (self.0 & 0x20000000000000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn abs_a(self) -> bool {
        (self.0 & 0x40000000000000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn abs_b(self) -> bool {
        (self.0 & 0x100000000000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn f_comp(self) -> super::operand_enums::FComp {
        unsafe { core::mem::transmute(((self.0 >> 48) & 0xF) as u8) }
    }
    #[inline(always)]
    #[must_use]
    pub fn src_pred(self) -> u32 {
        ((self.0 >> 39) & 0x7) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn src_pred_inv(self) -> bool {
        (self.0 & 0x40000000000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn bop(self) -> super::operand_enums::BoolOp {
        super::operand_enums::BoolOp::from(((self.0 >> 45) & 0x3) as u8)
    }
    #[inline(always)]
    #[must_use]
    pub fn ftz(self) -> bool {
        (self.0 & 0x80000000000000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn b_val(self) -> bool {
        (self.0 & 0x10000000000000) != 0
    }
}

/// Decoded `InstFsetpR` instruction.
#[derive(Clone, Copy)]
pub struct InstFsetpR(u64);

impl InstFsetpR {
    /// Creates a new decoder from a raw opcode word.
    #[inline(always)]
    #[must_use]
    pub const fn new(opcode: u64) -> Self {
        Self(opcode)
    }
    #[inline(always)]
    #[must_use]
    pub fn dest_pred(self) -> u32 {
        ((self.0 >> 3) & 0x7) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn dest_pred_inv(self) -> u32 {
        (self.0 & 0x7) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn src_a(self) -> u32 {
        ((self.0 >> 8) & 0xFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn src_b(self) -> u32 {
        ((self.0 >> 20) & 0xFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn pred(self) -> u32 {
        ((self.0 >> 16) & 0x7) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn pred_inv(self) -> bool {
        (self.0 & 0x80000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn write_cc(self) -> bool {
        (self.0 & 0x800000000000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn neg_a(self) -> bool {
        (self.0 & 0x80000000000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn neg_b(self) -> bool {
        (self.0 & 0x40) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn abs_a(self) -> bool {
        (self.0 & 0x80) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn abs_b(self) -> bool {
        (self.0 & 0x100000000000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn f_comp(self) -> super::operand_enums::FComp {
        unsafe { core::mem::transmute(((self.0 >> 48) & 0xF) as u8) }
    }
    #[inline(always)]
    #[must_use]
    pub fn src_pred(self) -> u32 {
        ((self.0 >> 39) & 0x7) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn src_pred_inv(self) -> bool {
        (self.0 & 0x40000000000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn bop(self) -> super::operand_enums::BoolOp {
        super::operand_enums::BoolOp::from(((self.0 >> 45) & 0x3) as u8)
    }
    #[inline(always)]
    #[must_use]
    pub fn ftz(self) -> bool {
        (self.0 & 0x800000000000) != 0
    }
}

/// Decoded `InstFsetpI` instruction.
#[derive(Clone, Copy)]
pub struct InstFsetpI(u64);

impl InstFsetpI {
    /// Creates a new decoder from a raw opcode word.
    #[inline(always)]
    #[must_use]
    pub const fn new(opcode: u64) -> Self {
        Self(opcode)
    }
    #[inline(always)]
    #[must_use]
    pub fn dest_pred(self) -> u32 {
        ((self.0 >> 3) & 0x7) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn dest_pred_inv(self) -> u32 {
        (self.0 & 0x7) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn src_a(self) -> u32 {
        ((self.0 >> 8) & 0xFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn imm20(self) -> u32 {
        (((self.0 >> 37) & 0x80000) | ((self.0 >> 20) & 0x7FFFF)) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn pred(self) -> u32 {
        ((self.0 >> 16) & 0x7) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn pred_inv(self) -> bool {
        (self.0 & 0x80000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn write_cc(self) -> bool {
        (self.0 & 0x800000000000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn neg_a(self) -> bool {
        (self.0 & 0x80000000000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn neg_b(self) -> bool {
        (self.0 & 0x40) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn abs_a(self) -> bool {
        (self.0 & 0x80) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn abs_b(self) -> bool {
        (self.0 & 0x100000000000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn f_comp(self) -> super::operand_enums::FComp {
        unsafe { core::mem::transmute(((self.0 >> 48) & 0xF) as u8) }
    }
    #[inline(always)]
    #[must_use]
    pub fn src_pred(self) -> u32 {
        ((self.0 >> 39) & 0x7) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn src_pred_inv(self) -> bool {
        (self.0 & 0x40000000000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn bop(self) -> super::operand_enums::BoolOp {
        super::operand_enums::BoolOp::from(((self.0 >> 45) & 0x3) as u8)
    }
    #[inline(always)]
    #[must_use]
    pub fn ftz(self) -> bool {
        (self.0 & 0x800000000000) != 0
    }
}

/// Decoded `InstFsetpC` instruction.
#[derive(Clone, Copy)]
pub struct InstFsetpC(u64);

impl InstFsetpC {
    /// Creates a new decoder from a raw opcode word.
    #[inline(always)]
    #[must_use]
    pub const fn new(opcode: u64) -> Self {
        Self(opcode)
    }
    #[inline(always)]
    #[must_use]
    pub fn dest_pred(self) -> u32 {
        ((self.0 >> 3) & 0x7) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn dest_pred_inv(self) -> u32 {
        (self.0 & 0x7) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn src_a(self) -> u32 {
        ((self.0 >> 8) & 0xFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn cbuf_slot(self) -> u32 {
        ((self.0 >> 34) & 0x1F) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn cbuf_offset(self) -> u32 {
        ((self.0 >> 20) & 0x3FFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn pred(self) -> u32 {
        ((self.0 >> 16) & 0x7) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn pred_inv(self) -> bool {
        (self.0 & 0x80000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn write_cc(self) -> bool {
        (self.0 & 0x800000000000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn neg_a(self) -> bool {
        (self.0 & 0x80000000000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn neg_b(self) -> bool {
        (self.0 & 0x40) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn abs_a(self) -> bool {
        (self.0 & 0x80) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn abs_b(self) -> bool {
        (self.0 & 0x100000000000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn f_comp(self) -> super::operand_enums::FComp {
        unsafe { core::mem::transmute(((self.0 >> 48) & 0xF) as u8) }
    }
    #[inline(always)]
    #[must_use]
    pub fn src_pred(self) -> u32 {
        ((self.0 >> 39) & 0x7) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn src_pred_inv(self) -> bool {
        (self.0 & 0x40000000000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn bop(self) -> super::operand_enums::BoolOp {
        super::operand_enums::BoolOp::from(((self.0 >> 45) & 0x3) as u8)
    }
    #[inline(always)]
    #[must_use]
    pub fn ftz(self) -> bool {
        (self.0 & 0x800000000000) != 0
    }
}

/// Decoded `InstFswzadd` instruction.
#[derive(Clone, Copy)]
pub struct InstFswzadd(u64);

impl InstFswzadd {
    /// Creates a new decoder from a raw opcode word.
    #[inline(always)]
    #[must_use]
    pub const fn new(opcode: u64) -> Self {
        Self(opcode)
    }
    #[inline(always)]
    #[must_use]
    pub fn dest(self) -> u32 {
        (self.0 & 0xFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn src_a(self) -> u32 {
        ((self.0 >> 8) & 0xFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn src_b(self) -> u32 {
        ((self.0 >> 20) & 0xFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn pred(self) -> u32 {
        ((self.0 >> 16) & 0x7) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn pred_inv(self) -> bool {
        (self.0 & 0x80000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn write_cc(self) -> bool {
        (self.0 & 0x800000000000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn ftz(self) -> bool {
        (self.0 & 0x100000000000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn round_mode(self) -> super::operand_enums::RoundMode {
        unsafe { core::mem::transmute(((self.0 >> 39) & 0x3) as u8) }
    }
    #[inline(always)]
    #[must_use]
    pub fn ndv(self) -> bool {
        (self.0 & 0x4000000000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn pn_word(self) -> u32 {
        ((self.0 >> 28) & 0xFF) as u32
    }
}

/// Decoded `InstGetcrsptr` instruction.
#[derive(Clone, Copy)]
pub struct InstGetcrsptr(u64);

impl InstGetcrsptr {
    /// Creates a new decoder from a raw opcode word.
    #[inline(always)]
    #[must_use]
    pub const fn new(opcode: u64) -> Self {
        Self(opcode)
    }
    #[inline(always)]
    #[must_use]
    pub fn dest(self) -> u32 {
        (self.0 & 0xFF) as u32
    }
}

/// Decoded `InstGetlmembase` instruction.
#[derive(Clone, Copy)]
pub struct InstGetlmembase(u64);

impl InstGetlmembase {
    /// Creates a new decoder from a raw opcode word.
    #[inline(always)]
    #[must_use]
    pub const fn new(opcode: u64) -> Self {
        Self(opcode)
    }
    #[inline(always)]
    #[must_use]
    pub fn dest(self) -> u32 {
        (self.0 & 0xFF) as u32
    }
}

/// Decoded `InstHadd2R` instruction.
#[derive(Clone, Copy)]
pub struct InstHadd2R(u64);

impl InstHadd2R {
    /// Creates a new decoder from a raw opcode word.
    #[inline(always)]
    #[must_use]
    pub const fn new(opcode: u64) -> Self {
        Self(opcode)
    }
    #[inline(always)]
    #[must_use]
    pub fn dest(self) -> u32 {
        (self.0 & 0xFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn src_a(self) -> u32 {
        ((self.0 >> 8) & 0xFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn src_b(self) -> u32 {
        ((self.0 >> 20) & 0xFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn o_fmt(self) -> super::operand_enums::OFmt {
        unsafe { core::mem::transmute(((self.0 >> 49) & 0x3) as u8) }
    }
    #[inline(always)]
    #[must_use]
    pub fn a_swizzle(self) -> super::operand_enums::HalfSwizzle {
        unsafe { core::mem::transmute(((self.0 >> 47) & 0x3) as u8) }
    }
    #[inline(always)]
    #[must_use]
    pub fn b_swizzle(self) -> super::operand_enums::HalfSwizzle {
        unsafe { core::mem::transmute(((self.0 >> 28) & 0x3) as u8) }
    }
    #[inline(always)]
    #[must_use]
    pub fn pred(self) -> u32 {
        ((self.0 >> 16) & 0x7) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn pred_inv(self) -> bool {
        (self.0 & 0x80000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn neg_a(self) -> bool {
        (self.0 & 0x80000000000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn neg_b(self) -> bool {
        (self.0 & 0x80000000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn abs_a(self) -> bool {
        (self.0 & 0x100000000000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn abs_b(self) -> bool {
        (self.0 & 0x40000000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn sat(self) -> bool {
        (self.0 & 0x100000000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn ftz(self) -> bool {
        (self.0 & 0x8000000000) != 0
    }
}

/// Decoded `InstHadd2I` instruction.
#[derive(Clone, Copy)]
pub struct InstHadd2I(u64);

impl InstHadd2I {
    /// Creates a new decoder from a raw opcode word.
    #[inline(always)]
    #[must_use]
    pub const fn new(opcode: u64) -> Self {
        Self(opcode)
    }
    #[inline(always)]
    #[must_use]
    pub fn dest(self) -> u32 {
        (self.0 & 0xFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn src_a(self) -> u32 {
        ((self.0 >> 8) & 0xFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn bimm_h0(self) -> u32 {
        ((self.0 >> 20) & 0x3FF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn bimm_h1(self) -> u32 {
        (((self.0 >> 47) & 0x200) | ((self.0 >> 30) & 0x1FF)) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn o_fmt(self) -> super::operand_enums::OFmt {
        unsafe { core::mem::transmute(((self.0 >> 49) & 0x3) as u8) }
    }
    #[inline(always)]
    #[must_use]
    pub fn a_swizzle(self) -> super::operand_enums::HalfSwizzle {
        unsafe { core::mem::transmute(((self.0 >> 47) & 0x3) as u8) }
    }
    #[inline(always)]
    #[must_use]
    pub fn pred(self) -> u32 {
        ((self.0 >> 16) & 0x7) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn pred_inv(self) -> bool {
        (self.0 & 0x80000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn neg_a(self) -> bool {
        (self.0 & 0x80000000000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn abs_a(self) -> bool {
        (self.0 & 0x100000000000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn sat(self) -> bool {
        (self.0 & 0x10000000000000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn ftz(self) -> bool {
        (self.0 & 0x8000000000) != 0
    }
}

/// Decoded `InstHadd2C` instruction.
#[derive(Clone, Copy)]
pub struct InstHadd2C(u64);

impl InstHadd2C {
    /// Creates a new decoder from a raw opcode word.
    #[inline(always)]
    #[must_use]
    pub const fn new(opcode: u64) -> Self {
        Self(opcode)
    }
    #[inline(always)]
    #[must_use]
    pub fn dest(self) -> u32 {
        (self.0 & 0xFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn src_a(self) -> u32 {
        ((self.0 >> 8) & 0xFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn cbuf_slot(self) -> u32 {
        ((self.0 >> 34) & 0x1F) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn cbuf_offset(self) -> u32 {
        ((self.0 >> 20) & 0x3FFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn o_fmt(self) -> super::operand_enums::OFmt {
        unsafe { core::mem::transmute(((self.0 >> 49) & 0x3) as u8) }
    }
    #[inline(always)]
    #[must_use]
    pub fn a_swizzle(self) -> super::operand_enums::HalfSwizzle {
        unsafe { core::mem::transmute(((self.0 >> 47) & 0x3) as u8) }
    }
    #[inline(always)]
    #[must_use]
    pub fn pred(self) -> u32 {
        ((self.0 >> 16) & 0x7) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn pred_inv(self) -> bool {
        (self.0 & 0x80000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn neg_a(self) -> bool {
        (self.0 & 0x80000000000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn neg_b(self) -> bool {
        (self.0 & 0x100000000000000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn abs_a(self) -> bool {
        (self.0 & 0x100000000000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn abs_b(self) -> bool {
        (self.0 & 0x40000000000000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn sat(self) -> bool {
        (self.0 & 0x10000000000000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn ftz(self) -> bool {
        (self.0 & 0x8000000000) != 0
    }
}

/// Decoded `InstHadd232i` instruction.
#[derive(Clone, Copy)]
pub struct InstHadd232i(u64);

impl InstHadd232i {
    /// Creates a new decoder from a raw opcode word.
    #[inline(always)]
    #[must_use]
    pub const fn new(opcode: u64) -> Self {
        Self(opcode)
    }
    #[inline(always)]
    #[must_use]
    pub fn dest(self) -> u32 {
        (self.0 & 0xFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn src_a(self) -> u32 {
        ((self.0 >> 8) & 0xFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn imm(self) -> u32 {
        (self.0 >> 20) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn a_swizzle(self) -> super::operand_enums::HalfSwizzle {
        unsafe { core::mem::transmute(((self.0 >> 53) & 0x3) as u8) }
    }
    #[inline(always)]
    #[must_use]
    pub fn pred(self) -> u32 {
        ((self.0 >> 16) & 0x7) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn pred_inv(self) -> bool {
        (self.0 & 0x80000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn neg_a(self) -> bool {
        (self.0 & 0x100000000000000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn sat(self) -> bool {
        (self.0 & 0x10000000000000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn ftz(self) -> bool {
        (self.0 & 0x80000000000000) != 0
    }
}

/// Decoded `InstHfma2R` instruction.
#[derive(Clone, Copy)]
pub struct InstHfma2R(u64);

impl InstHfma2R {
    /// Creates a new decoder from a raw opcode word.
    #[inline(always)]
    #[must_use]
    pub const fn new(opcode: u64) -> Self {
        Self(opcode)
    }
    #[inline(always)]
    #[must_use]
    pub fn dest(self) -> u32 {
        (self.0 & 0xFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn src_a(self) -> u32 {
        ((self.0 >> 8) & 0xFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn src_b(self) -> u32 {
        ((self.0 >> 20) & 0xFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn src_c(self) -> u32 {
        ((self.0 >> 39) & 0xFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn o_fmt(self) -> super::operand_enums::OFmt {
        unsafe { core::mem::transmute(((self.0 >> 49) & 0x3) as u8) }
    }
    #[inline(always)]
    #[must_use]
    pub fn a_swizzle(self) -> super::operand_enums::HalfSwizzle {
        unsafe { core::mem::transmute(((self.0 >> 47) & 0x3) as u8) }
    }
    #[inline(always)]
    #[must_use]
    pub fn b_swizzle(self) -> super::operand_enums::HalfSwizzle {
        unsafe { core::mem::transmute(((self.0 >> 28) & 0x3) as u8) }
    }
    #[inline(always)]
    #[must_use]
    pub fn c_swizzle(self) -> super::operand_enums::HalfSwizzle {
        unsafe { core::mem::transmute(((self.0 >> 35) & 0x3) as u8) }
    }
    #[inline(always)]
    #[must_use]
    pub fn pred(self) -> u32 {
        ((self.0 >> 16) & 0x7) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn pred_inv(self) -> bool {
        (self.0 & 0x80000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn neg_a(self) -> bool {
        (self.0 & 0x80000000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn neg_c(self) -> bool {
        (self.0 & 0x40000000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn sat(self) -> bool {
        (self.0 & 0x100000000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn fmz(self) -> super::operand_enums::FmzMode {
        super::operand_enums::FmzMode::from(((self.0 >> 37) & 0x3) as u8)
    }
}

/// Decoded `InstHfma2I` instruction.
#[derive(Clone, Copy)]
pub struct InstHfma2I(u64);

impl InstHfma2I {
    /// Creates a new decoder from a raw opcode word.
    #[inline(always)]
    #[must_use]
    pub const fn new(opcode: u64) -> Self {
        Self(opcode)
    }
    #[inline(always)]
    #[must_use]
    pub fn dest(self) -> u32 {
        (self.0 & 0xFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn src_a(self) -> u32 {
        ((self.0 >> 8) & 0xFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn bimm_h0(self) -> u32 {
        ((self.0 >> 20) & 0x3FF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn bimm_h1(self) -> u32 {
        (((self.0 >> 47) & 0x200) | ((self.0 >> 30) & 0x1FF)) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn src_c(self) -> u32 {
        ((self.0 >> 39) & 0xFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn o_fmt(self) -> super::operand_enums::OFmt {
        unsafe { core::mem::transmute(((self.0 >> 49) & 0x3) as u8) }
    }
    #[inline(always)]
    #[must_use]
    pub fn a_swizzle(self) -> super::operand_enums::HalfSwizzle {
        unsafe { core::mem::transmute(((self.0 >> 47) & 0x3) as u8) }
    }
    #[inline(always)]
    #[must_use]
    pub fn c_swizzle(self) -> super::operand_enums::HalfSwizzle {
        unsafe { core::mem::transmute(((self.0 >> 53) & 0x3) as u8) }
    }
    #[inline(always)]
    #[must_use]
    pub fn pred(self) -> u32 {
        ((self.0 >> 16) & 0x7) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn pred_inv(self) -> bool {
        (self.0 & 0x80000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn neg_c(self) -> bool {
        (self.0 & 0x8000000000000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn sat(self) -> bool {
        (self.0 & 0x10000000000000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn fmz(self) -> super::operand_enums::FmzMode {
        super::operand_enums::FmzMode::from(((self.0 >> 57) & 0x3) as u8)
    }
}

/// Decoded `InstHfma2C` instruction.
#[derive(Clone, Copy)]
pub struct InstHfma2C(u64);

impl InstHfma2C {
    /// Creates a new decoder from a raw opcode word.
    #[inline(always)]
    #[must_use]
    pub const fn new(opcode: u64) -> Self {
        Self(opcode)
    }
    #[inline(always)]
    #[must_use]
    pub fn dest(self) -> u32 {
        (self.0 & 0xFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn src_a(self) -> u32 {
        ((self.0 >> 8) & 0xFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn cbuf_slot(self) -> u32 {
        ((self.0 >> 34) & 0x1F) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn cbuf_offset(self) -> u32 {
        ((self.0 >> 20) & 0x3FFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn src_c(self) -> u32 {
        ((self.0 >> 39) & 0xFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn o_fmt(self) -> super::operand_enums::OFmt {
        unsafe { core::mem::transmute(((self.0 >> 49) & 0x3) as u8) }
    }
    #[inline(always)]
    #[must_use]
    pub fn a_swizzle(self) -> super::operand_enums::HalfSwizzle {
        unsafe { core::mem::transmute(((self.0 >> 47) & 0x3) as u8) }
    }
    #[inline(always)]
    #[must_use]
    pub fn c_swizzle(self) -> super::operand_enums::HalfSwizzle {
        unsafe { core::mem::transmute(((self.0 >> 53) & 0x3) as u8) }
    }
    #[inline(always)]
    #[must_use]
    pub fn pred(self) -> u32 {
        ((self.0 >> 16) & 0x7) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn pred_inv(self) -> bool {
        (self.0 & 0x80000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn neg_a(self) -> bool {
        (self.0 & 0x100000000000000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn neg_c(self) -> bool {
        (self.0 & 0x8000000000000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn sat(self) -> bool {
        (self.0 & 0x10000000000000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn fmz(self) -> super::operand_enums::FmzMode {
        super::operand_enums::FmzMode::from(((self.0 >> 57) & 0x3) as u8)
    }
}

/// Decoded `InstHfma2Rc` instruction.
#[derive(Clone, Copy)]
pub struct InstHfma2Rc(u64);

impl InstHfma2Rc {
    /// Creates a new decoder from a raw opcode word.
    #[inline(always)]
    #[must_use]
    pub const fn new(opcode: u64) -> Self {
        Self(opcode)
    }
    #[inline(always)]
    #[must_use]
    pub fn dest(self) -> u32 {
        (self.0 & 0xFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn src_a(self) -> u32 {
        ((self.0 >> 8) & 0xFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn cbuf_slot(self) -> u32 {
        ((self.0 >> 34) & 0x1F) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn cbuf_offset(self) -> u32 {
        ((self.0 >> 20) & 0x3FFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn src_c(self) -> u32 {
        ((self.0 >> 39) & 0xFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn o_fmt(self) -> super::operand_enums::OFmt {
        unsafe { core::mem::transmute(((self.0 >> 49) & 0x3) as u8) }
    }
    #[inline(always)]
    #[must_use]
    pub fn a_swizzle(self) -> super::operand_enums::HalfSwizzle {
        unsafe { core::mem::transmute(((self.0 >> 47) & 0x3) as u8) }
    }
    #[inline(always)]
    #[must_use]
    pub fn c_swizzle(self) -> super::operand_enums::HalfSwizzle {
        unsafe { core::mem::transmute(((self.0 >> 53) & 0x3) as u8) }
    }
    #[inline(always)]
    #[must_use]
    pub fn pred(self) -> u32 {
        ((self.0 >> 16) & 0x7) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn pred_inv(self) -> bool {
        (self.0 & 0x80000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn neg_a(self) -> bool {
        (self.0 & 0x100000000000000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn neg_c(self) -> bool {
        (self.0 & 0x8000000000000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn sat(self) -> bool {
        (self.0 & 0x10000000000000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn fmz(self) -> super::operand_enums::FmzMode {
        super::operand_enums::FmzMode::from(((self.0 >> 57) & 0x3) as u8)
    }
}

/// Decoded `InstHfma232i` instruction.
#[derive(Clone, Copy)]
pub struct InstHfma232i(u64);

impl InstHfma232i {
    /// Creates a new decoder from a raw opcode word.
    #[inline(always)]
    #[must_use]
    pub const fn new(opcode: u64) -> Self {
        Self(opcode)
    }
    #[inline(always)]
    #[must_use]
    pub fn dest(self) -> u32 {
        (self.0 & 0xFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn src_a(self) -> u32 {
        ((self.0 >> 8) & 0xFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn imm(self) -> u32 {
        (self.0 >> 20) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn a_swizzle(self) -> super::operand_enums::HalfSwizzle {
        unsafe { core::mem::transmute(((self.0 >> 47) & 0x3) as u8) }
    }
    #[inline(always)]
    #[must_use]
    pub fn pred(self) -> u32 {
        ((self.0 >> 16) & 0x7) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn pred_inv(self) -> bool {
        (self.0 & 0x80000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn neg_c(self) -> bool {
        (self.0 & 0x8000000000000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn fmz(self) -> super::operand_enums::FmzMode {
        super::operand_enums::FmzMode::from(((self.0 >> 57) & 0x3) as u8)
    }
}

/// Decoded `InstHmul2R` instruction.
#[derive(Clone, Copy)]
pub struct InstHmul2R(u64);

impl InstHmul2R {
    /// Creates a new decoder from a raw opcode word.
    #[inline(always)]
    #[must_use]
    pub const fn new(opcode: u64) -> Self {
        Self(opcode)
    }
    #[inline(always)]
    #[must_use]
    pub fn dest(self) -> u32 {
        (self.0 & 0xFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn src_a(self) -> u32 {
        ((self.0 >> 8) & 0xFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn src_b(self) -> u32 {
        ((self.0 >> 20) & 0xFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn o_fmt(self) -> super::operand_enums::OFmt {
        unsafe { core::mem::transmute(((self.0 >> 49) & 0x3) as u8) }
    }
    #[inline(always)]
    #[must_use]
    pub fn a_swizzle(self) -> super::operand_enums::HalfSwizzle {
        unsafe { core::mem::transmute(((self.0 >> 47) & 0x3) as u8) }
    }
    #[inline(always)]
    #[must_use]
    pub fn b_swizzle(self) -> super::operand_enums::HalfSwizzle {
        unsafe { core::mem::transmute(((self.0 >> 28) & 0x3) as u8) }
    }
    #[inline(always)]
    #[must_use]
    pub fn pred(self) -> u32 {
        ((self.0 >> 16) & 0x7) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn pred_inv(self) -> bool {
        (self.0 & 0x80000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn neg_a(self) -> bool {
        (self.0 & 0x80000000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn abs_a(self) -> bool {
        (self.0 & 0x100000000000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn abs_b(self) -> bool {
        (self.0 & 0x40000000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn sat(self) -> bool {
        (self.0 & 0x100000000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn fmz(self) -> super::operand_enums::FmzMode {
        super::operand_enums::FmzMode::from(((self.0 >> 39) & 0x3) as u8)
    }
}

/// Decoded `InstHmul2I` instruction.
#[derive(Clone, Copy)]
pub struct InstHmul2I(u64);

impl InstHmul2I {
    /// Creates a new decoder from a raw opcode word.
    #[inline(always)]
    #[must_use]
    pub const fn new(opcode: u64) -> Self {
        Self(opcode)
    }
    #[inline(always)]
    #[must_use]
    pub fn dest(self) -> u32 {
        (self.0 & 0xFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn src_a(self) -> u32 {
        ((self.0 >> 8) & 0xFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn bimm_h0(self) -> u32 {
        ((self.0 >> 20) & 0x3FF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn bimm_h1(self) -> u32 {
        (((self.0 >> 47) & 0x200) | ((self.0 >> 30) & 0x1FF)) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn o_fmt(self) -> super::operand_enums::OFmt {
        unsafe { core::mem::transmute(((self.0 >> 49) & 0x3) as u8) }
    }
    #[inline(always)]
    #[must_use]
    pub fn a_swizzle(self) -> super::operand_enums::HalfSwizzle {
        unsafe { core::mem::transmute(((self.0 >> 47) & 0x3) as u8) }
    }
    #[inline(always)]
    #[must_use]
    pub fn pred(self) -> u32 {
        ((self.0 >> 16) & 0x7) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn pred_inv(self) -> bool {
        (self.0 & 0x80000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn neg_a(self) -> bool {
        (self.0 & 0x80000000000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn abs_a(self) -> bool {
        (self.0 & 0x100000000000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn sat(self) -> bool {
        (self.0 & 0x10000000000000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn fmz(self) -> super::operand_enums::FmzMode {
        super::operand_enums::FmzMode::from(((self.0 >> 39) & 0x3) as u8)
    }
}

/// Decoded `InstHmul2C` instruction.
#[derive(Clone, Copy)]
pub struct InstHmul2C(u64);

impl InstHmul2C {
    /// Creates a new decoder from a raw opcode word.
    #[inline(always)]
    #[must_use]
    pub const fn new(opcode: u64) -> Self {
        Self(opcode)
    }
    #[inline(always)]
    #[must_use]
    pub fn dest(self) -> u32 {
        (self.0 & 0xFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn src_a(self) -> u32 {
        ((self.0 >> 8) & 0xFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn cbuf_slot(self) -> u32 {
        ((self.0 >> 34) & 0x1F) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn cbuf_offset(self) -> u32 {
        ((self.0 >> 20) & 0x3FFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn o_fmt(self) -> super::operand_enums::OFmt {
        unsafe { core::mem::transmute(((self.0 >> 49) & 0x3) as u8) }
    }
    #[inline(always)]
    #[must_use]
    pub fn a_swizzle(self) -> super::operand_enums::HalfSwizzle {
        unsafe { core::mem::transmute(((self.0 >> 47) & 0x3) as u8) }
    }
    #[inline(always)]
    #[must_use]
    pub fn pred(self) -> u32 {
        ((self.0 >> 16) & 0x7) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn pred_inv(self) -> bool {
        (self.0 & 0x80000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn neg_a(self) -> bool {
        (self.0 & 0x80000000000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn abs_a(self) -> bool {
        (self.0 & 0x100000000000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn abs_b(self) -> bool {
        (self.0 & 0x40000000000000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn sat(self) -> bool {
        (self.0 & 0x10000000000000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn fmz(self) -> super::operand_enums::FmzMode {
        super::operand_enums::FmzMode::from(((self.0 >> 39) & 0x3) as u8)
    }
}

/// Decoded `InstHmul232i` instruction.
#[derive(Clone, Copy)]
pub struct InstHmul232i(u64);

impl InstHmul232i {
    /// Creates a new decoder from a raw opcode word.
    #[inline(always)]
    #[must_use]
    pub const fn new(opcode: u64) -> Self {
        Self(opcode)
    }
    #[inline(always)]
    #[must_use]
    pub fn dest(self) -> u32 {
        (self.0 & 0xFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn src_a(self) -> u32 {
        ((self.0 >> 8) & 0xFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn imm32(self) -> u32 {
        (self.0 >> 20) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn a_swizzle(self) -> super::operand_enums::HalfSwizzle {
        unsafe { core::mem::transmute(((self.0 >> 53) & 0x3) as u8) }
    }
    #[inline(always)]
    #[must_use]
    pub fn pred(self) -> u32 {
        ((self.0 >> 16) & 0x7) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn pred_inv(self) -> bool {
        (self.0 & 0x80000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn sat(self) -> bool {
        (self.0 & 0x10000000000000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn fmz(self) -> super::operand_enums::FmzMode {
        super::operand_enums::FmzMode::from(((self.0 >> 55) & 0x3) as u8)
    }
}

/// Decoded `InstHset2R` instruction.
#[derive(Clone, Copy)]
pub struct InstHset2R(u64);

impl InstHset2R {
    /// Creates a new decoder from a raw opcode word.
    #[inline(always)]
    #[must_use]
    pub const fn new(opcode: u64) -> Self {
        Self(opcode)
    }
    #[inline(always)]
    #[must_use]
    pub fn dest(self) -> u32 {
        (self.0 & 0xFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn src_a(self) -> u32 {
        ((self.0 >> 8) & 0xFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn src_b(self) -> u32 {
        ((self.0 >> 20) & 0xFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn a_swizzle(self) -> super::operand_enums::HalfSwizzle {
        unsafe { core::mem::transmute(((self.0 >> 47) & 0x3) as u8) }
    }
    #[inline(always)]
    #[must_use]
    pub fn b_swizzle(self) -> super::operand_enums::HalfSwizzle {
        unsafe { core::mem::transmute(((self.0 >> 28) & 0x3) as u8) }
    }
    #[inline(always)]
    #[must_use]
    pub fn pred(self) -> u32 {
        ((self.0 >> 16) & 0x7) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn pred_inv(self) -> bool {
        (self.0 & 0x80000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn neg_a(self) -> bool {
        (self.0 & 0x80000000000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn abs_a(self) -> bool {
        (self.0 & 0x100000000000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn neg_b(self) -> bool {
        (self.0 & 0x80000000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn abs_b(self) -> bool {
        (self.0 & 0x40000000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn bval(self) -> bool {
        (self.0 & 0x2000000000000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn cmp(self) -> super::operand_enums::FComp {
        unsafe { core::mem::transmute(((self.0 >> 35) & 0xF) as u8) }
    }
    #[inline(always)]
    #[must_use]
    pub fn bop(self) -> super::operand_enums::BoolOp {
        super::operand_enums::BoolOp::from(((self.0 >> 45) & 0x3) as u8)
    }
    #[inline(always)]
    #[must_use]
    pub fn src_pred(self) -> u32 {
        ((self.0 >> 39) & 0x7) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn src_pred_inv(self) -> bool {
        (self.0 & 0x40000000000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn ftz(self) -> bool {
        (self.0 & 0x4000000000000) != 0
    }
}

/// Decoded `InstHset2I` instruction.
#[derive(Clone, Copy)]
pub struct InstHset2I(u64);

impl InstHset2I {
    /// Creates a new decoder from a raw opcode word.
    #[inline(always)]
    #[must_use]
    pub const fn new(opcode: u64) -> Self {
        Self(opcode)
    }
    #[inline(always)]
    #[must_use]
    pub fn dest(self) -> u32 {
        (self.0 & 0xFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn src_a(self) -> u32 {
        ((self.0 >> 8) & 0xFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn bimm_h0(self) -> u32 {
        ((self.0 >> 20) & 0x3FF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn bimm_h1(self) -> u32 {
        (((self.0 >> 47) & 0x200) | ((self.0 >> 30) & 0x1FF)) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn a_swizzle(self) -> super::operand_enums::HalfSwizzle {
        unsafe { core::mem::transmute(((self.0 >> 47) & 0x3) as u8) }
    }
    #[inline(always)]
    #[must_use]
    pub fn pred(self) -> u32 {
        ((self.0 >> 16) & 0x7) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn pred_inv(self) -> bool {
        (self.0 & 0x80000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn neg_a(self) -> bool {
        (self.0 & 0x80000000000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn abs_a(self) -> bool {
        (self.0 & 0x100000000000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn bval(self) -> bool {
        (self.0 & 0x20000000000000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn cmp(self) -> super::operand_enums::FComp {
        unsafe { core::mem::transmute(((self.0 >> 49) & 0xF) as u8) }
    }
    #[inline(always)]
    #[must_use]
    pub fn bop(self) -> super::operand_enums::BoolOp {
        super::operand_enums::BoolOp::from(((self.0 >> 45) & 0x3) as u8)
    }
    #[inline(always)]
    #[must_use]
    pub fn src_pred(self) -> u32 {
        ((self.0 >> 39) & 0x7) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn src_pred_inv(self) -> bool {
        (self.0 & 0x40000000000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn ftz(self) -> bool {
        (self.0 & 0x40000000000000) != 0
    }
}

/// Decoded `InstHset2C` instruction.
#[derive(Clone, Copy)]
pub struct InstHset2C(u64);

impl InstHset2C {
    /// Creates a new decoder from a raw opcode word.
    #[inline(always)]
    #[must_use]
    pub const fn new(opcode: u64) -> Self {
        Self(opcode)
    }
    #[inline(always)]
    #[must_use]
    pub fn dest(self) -> u32 {
        (self.0 & 0xFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn src_a(self) -> u32 {
        ((self.0 >> 8) & 0xFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn cbuf_slot(self) -> u32 {
        ((self.0 >> 34) & 0x1F) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn cbuf_offset(self) -> u32 {
        ((self.0 >> 20) & 0x3FFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn a_swizzle(self) -> super::operand_enums::HalfSwizzle {
        unsafe { core::mem::transmute(((self.0 >> 47) & 0x3) as u8) }
    }
    #[inline(always)]
    #[must_use]
    pub fn pred(self) -> u32 {
        ((self.0 >> 16) & 0x7) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn pred_inv(self) -> bool {
        (self.0 & 0x80000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn neg_a(self) -> bool {
        (self.0 & 0x80000000000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn abs_a(self) -> bool {
        (self.0 & 0x100000000000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn neg_b(self) -> bool {
        (self.0 & 0x100000000000000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn bval(self) -> bool {
        (self.0 & 0x20000000000000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn cmp(self) -> super::operand_enums::FComp {
        unsafe { core::mem::transmute(((self.0 >> 49) & 0xF) as u8) }
    }
    #[inline(always)]
    #[must_use]
    pub fn bop(self) -> super::operand_enums::BoolOp {
        super::operand_enums::BoolOp::from(((self.0 >> 45) & 0x3) as u8)
    }
    #[inline(always)]
    #[must_use]
    pub fn src_pred(self) -> u32 {
        ((self.0 >> 39) & 0x7) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn src_pred_inv(self) -> bool {
        (self.0 & 0x40000000000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn ftz(self) -> bool {
        (self.0 & 0x40000000000000) != 0
    }
}

/// Decoded `InstHsetp2R` instruction.
#[derive(Clone, Copy)]
pub struct InstHsetp2R(u64);

impl InstHsetp2R {
    /// Creates a new decoder from a raw opcode word.
    #[inline(always)]
    #[must_use]
    pub const fn new(opcode: u64) -> Self {
        Self(opcode)
    }
    #[inline(always)]
    #[must_use]
    pub fn dest_pred(self) -> u32 {
        ((self.0 >> 3) & 0x7) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn dest_pred_inv(self) -> u32 {
        (self.0 & 0x7) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn src_a(self) -> u32 {
        ((self.0 >> 8) & 0xFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn src_b(self) -> u32 {
        ((self.0 >> 20) & 0xFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn pred(self) -> u32 {
        ((self.0 >> 16) & 0x7) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn pred_inv(self) -> bool {
        (self.0 & 0x80000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn neg_a(self) -> bool {
        (self.0 & 0x80000000000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn neg_b(self) -> bool {
        (self.0 & 0x80000000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn abs_a(self) -> bool {
        (self.0 & 0x100000000000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn abs_b(self) -> bool {
        (self.0 & 0x40000000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn f_comp2(self) -> super::operand_enums::FComp {
        unsafe { core::mem::transmute(((self.0 >> 35) & 0xF) as u8) }
    }
    #[inline(always)]
    #[must_use]
    pub fn src_pred(self) -> u32 {
        ((self.0 >> 39) & 0x7) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn src_pred_inv(self) -> bool {
        (self.0 & 0x40000000000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn bop(self) -> super::operand_enums::BoolOp {
        super::operand_enums::BoolOp::from(((self.0 >> 45) & 0x3) as u8)
    }
    #[inline(always)]
    #[must_use]
    pub fn ftz(self) -> bool {
        (self.0 & 0x40) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn h_and(self) -> bool {
        (self.0 & 0x2000000000000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn a_swizzle(self) -> super::operand_enums::HalfSwizzle {
        unsafe { core::mem::transmute(((self.0 >> 47) & 0x3) as u8) }
    }
    #[inline(always)]
    #[must_use]
    pub fn b_swizzle(self) -> super::operand_enums::HalfSwizzle {
        unsafe { core::mem::transmute(((self.0 >> 28) & 0x3) as u8) }
    }
}

/// Decoded `InstHsetp2I` instruction.
#[derive(Clone, Copy)]
pub struct InstHsetp2I(u64);

impl InstHsetp2I {
    /// Creates a new decoder from a raw opcode word.
    #[inline(always)]
    #[must_use]
    pub const fn new(opcode: u64) -> Self {
        Self(opcode)
    }
    #[inline(always)]
    #[must_use]
    pub fn dest_pred(self) -> u32 {
        ((self.0 >> 3) & 0x7) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn dest_pred_inv(self) -> u32 {
        (self.0 & 0x7) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn src_a(self) -> u32 {
        ((self.0 >> 8) & 0xFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn pred(self) -> u32 {
        ((self.0 >> 16) & 0x7) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn pred_inv(self) -> bool {
        (self.0 & 0x80000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn bimm_h0(self) -> u32 {
        ((self.0 >> 20) & 0x3FF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn bimm_h1(self) -> u32 {
        (((self.0 >> 47) & 0x200) | ((self.0 >> 30) & 0x1FF)) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn neg_a(self) -> bool {
        (self.0 & 0x80000000000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn abs_a(self) -> bool {
        (self.0 & 0x100000000000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn f_comp(self) -> super::operand_enums::FComp {
        unsafe { core::mem::transmute(((self.0 >> 49) & 0xF) as u8) }
    }
    #[inline(always)]
    #[must_use]
    pub fn src_pred(self) -> u32 {
        ((self.0 >> 39) & 0x7) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn src_pred_inv(self) -> bool {
        (self.0 & 0x40000000000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn bop(self) -> super::operand_enums::BoolOp {
        super::operand_enums::BoolOp::from(((self.0 >> 45) & 0x3) as u8)
    }
    #[inline(always)]
    #[must_use]
    pub fn ftz(self) -> bool {
        (self.0 & 0x40) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn h_and(self) -> bool {
        (self.0 & 0x20000000000000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn a_swizzle(self) -> super::operand_enums::HalfSwizzle {
        unsafe { core::mem::transmute(((self.0 >> 47) & 0x3) as u8) }
    }
}

/// Decoded `InstHsetp2C` instruction.
#[derive(Clone, Copy)]
pub struct InstHsetp2C(u64);

impl InstHsetp2C {
    /// Creates a new decoder from a raw opcode word.
    #[inline(always)]
    #[must_use]
    pub const fn new(opcode: u64) -> Self {
        Self(opcode)
    }
    #[inline(always)]
    #[must_use]
    pub fn dest_pred(self) -> u32 {
        ((self.0 >> 3) & 0x7) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn dest_pred_inv(self) -> u32 {
        (self.0 & 0x7) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn src_a(self) -> u32 {
        ((self.0 >> 8) & 0xFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn cbuf_slot(self) -> u32 {
        ((self.0 >> 34) & 0x1F) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn cbuf_offset(self) -> u32 {
        ((self.0 >> 20) & 0x3FFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn pred(self) -> u32 {
        ((self.0 >> 16) & 0x7) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn pred_inv(self) -> bool {
        (self.0 & 0x80000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn neg_a(self) -> bool {
        (self.0 & 0x80000000000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn neg_b(self) -> bool {
        (self.0 & 0x100000000000000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn abs_a(self) -> bool {
        (self.0 & 0x100000000000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn abs_b(self) -> bool {
        (self.0 & 0x40000000000000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn f_comp(self) -> super::operand_enums::FComp {
        unsafe { core::mem::transmute(((self.0 >> 49) & 0xF) as u8) }
    }
    #[inline(always)]
    #[must_use]
    pub fn src_pred(self) -> u32 {
        ((self.0 >> 39) & 0x7) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn src_pred_inv(self) -> bool {
        (self.0 & 0x40000000000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn bop(self) -> super::operand_enums::BoolOp {
        super::operand_enums::BoolOp::from(((self.0 >> 45) & 0x3) as u8)
    }
    #[inline(always)]
    #[must_use]
    pub fn ftz(self) -> bool {
        (self.0 & 0x40) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn h_and(self) -> bool {
        (self.0 & 0x20000000000000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn a_swizzle(self) -> super::operand_enums::HalfSwizzle {
        unsafe { core::mem::transmute(((self.0 >> 47) & 0x3) as u8) }
    }
}

/// Decoded `InstI2fR` instruction.
#[derive(Clone, Copy)]
pub struct InstI2fR(u64);

impl InstI2fR {
    /// Creates a new decoder from a raw opcode word.
    #[inline(always)]
    #[must_use]
    pub const fn new(opcode: u64) -> Self {
        Self(opcode)
    }
    #[inline(always)]
    #[must_use]
    pub fn dest(self) -> u32 {
        (self.0 & 0xFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn src_b(self) -> u32 {
        ((self.0 >> 20) & 0xFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn pred(self) -> u32 {
        ((self.0 >> 16) & 0x7) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn pred_inv(self) -> bool {
        (self.0 & 0x80000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn write_cc(self) -> bool {
        (self.0 & 0x800000000000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn abs_b(self) -> bool {
        (self.0 & 0x2000000000000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn neg_b(self) -> bool {
        (self.0 & 0x200000000000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn byte_sel(self) -> super::operand_enums::ByteSel {
        unsafe { core::mem::transmute(((self.0 >> 41) & 0x3) as u8) }
    }
    #[inline(always)]
    #[must_use]
    pub fn round_mode(self) -> super::operand_enums::RoundMode {
        unsafe { core::mem::transmute(((self.0 >> 39) & 0x3) as u8) }
    }
    #[inline(always)]
    #[must_use]
    pub fn i_src_fmt(self) -> super::operand_enums::ISrcFmt {
        unsafe { core::mem::transmute((((self.0 >> 11) & 0x4) | ((self.0 >> 10) & 0x3)) as u8) }
    }
    #[inline(always)]
    #[must_use]
    pub fn dst_fmt(self) -> super::operand_enums::DstFmt {
        super::operand_enums::DstFmt::from(((self.0 >> 8) & 0x3) as u8)
    }
}

/// Decoded `InstI2fI` instruction.
#[derive(Clone, Copy)]
pub struct InstI2fI(u64);

impl InstI2fI {
    /// Creates a new decoder from a raw opcode word.
    #[inline(always)]
    #[must_use]
    pub const fn new(opcode: u64) -> Self {
        Self(opcode)
    }
    #[inline(always)]
    #[must_use]
    pub fn dest(self) -> u32 {
        (self.0 & 0xFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn imm20(self) -> u32 {
        (((self.0 >> 37) & 0x80000) | ((self.0 >> 20) & 0x7FFFF)) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn pred(self) -> u32 {
        ((self.0 >> 16) & 0x7) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn pred_inv(self) -> bool {
        (self.0 & 0x80000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn write_cc(self) -> bool {
        (self.0 & 0x800000000000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn abs_b(self) -> bool {
        (self.0 & 0x2000000000000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn neg_b(self) -> bool {
        (self.0 & 0x200000000000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn byte_sel(self) -> super::operand_enums::ByteSel {
        unsafe { core::mem::transmute(((self.0 >> 41) & 0x3) as u8) }
    }
    #[inline(always)]
    #[must_use]
    pub fn round_mode(self) -> super::operand_enums::RoundMode {
        unsafe { core::mem::transmute(((self.0 >> 39) & 0x3) as u8) }
    }
    #[inline(always)]
    #[must_use]
    pub fn i_src_fmt(self) -> super::operand_enums::ISrcFmt {
        unsafe { core::mem::transmute((((self.0 >> 11) & 0x4) | ((self.0 >> 10) & 0x3)) as u8) }
    }
    #[inline(always)]
    #[must_use]
    pub fn dst_fmt(self) -> super::operand_enums::DstFmt {
        super::operand_enums::DstFmt::from(((self.0 >> 8) & 0x3) as u8)
    }
}

/// Decoded `InstI2fC` instruction.
#[derive(Clone, Copy)]
pub struct InstI2fC(u64);

impl InstI2fC {
    /// Creates a new decoder from a raw opcode word.
    #[inline(always)]
    #[must_use]
    pub const fn new(opcode: u64) -> Self {
        Self(opcode)
    }
    #[inline(always)]
    #[must_use]
    pub fn dest(self) -> u32 {
        (self.0 & 0xFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn cbuf_slot(self) -> u32 {
        ((self.0 >> 34) & 0x1F) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn cbuf_offset(self) -> u32 {
        ((self.0 >> 20) & 0x3FFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn pred(self) -> u32 {
        ((self.0 >> 16) & 0x7) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn pred_inv(self) -> bool {
        (self.0 & 0x80000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn write_cc(self) -> bool {
        (self.0 & 0x800000000000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn abs_b(self) -> bool {
        (self.0 & 0x2000000000000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn neg_b(self) -> bool {
        (self.0 & 0x200000000000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn byte_sel(self) -> super::operand_enums::ByteSel {
        unsafe { core::mem::transmute(((self.0 >> 41) & 0x3) as u8) }
    }
    #[inline(always)]
    #[must_use]
    pub fn round_mode(self) -> super::operand_enums::RoundMode {
        unsafe { core::mem::transmute(((self.0 >> 39) & 0x3) as u8) }
    }
    #[inline(always)]
    #[must_use]
    pub fn i_src_fmt(self) -> super::operand_enums::ISrcFmt {
        unsafe { core::mem::transmute((((self.0 >> 11) & 0x4) | ((self.0 >> 10) & 0x3)) as u8) }
    }
    #[inline(always)]
    #[must_use]
    pub fn dst_fmt(self) -> super::operand_enums::DstFmt {
        super::operand_enums::DstFmt::from(((self.0 >> 8) & 0x3) as u8)
    }
}

/// Decoded `InstI2iR` instruction.
#[derive(Clone, Copy)]
pub struct InstI2iR(u64);

impl InstI2iR {
    /// Creates a new decoder from a raw opcode word.
    #[inline(always)]
    #[must_use]
    pub const fn new(opcode: u64) -> Self {
        Self(opcode)
    }
    #[inline(always)]
    #[must_use]
    pub fn dest(self) -> u32 {
        (self.0 & 0xFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn src_b(self) -> u32 {
        ((self.0 >> 20) & 0xFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn pred(self) -> u32 {
        ((self.0 >> 16) & 0x7) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn pred_inv(self) -> bool {
        (self.0 & 0x80000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn write_cc(self) -> bool {
        (self.0 & 0x800000000000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn sat(self) -> bool {
        (self.0 & 0x4000000000000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn abs_b(self) -> bool {
        (self.0 & 0x2000000000000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn neg_b(self) -> bool {
        (self.0 & 0x200000000000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn byte_sel(self) -> super::operand_enums::ByteSel {
        unsafe { core::mem::transmute(((self.0 >> 41) & 0x3) as u8) }
    }
    #[inline(always)]
    #[must_use]
    pub fn i_dst_fmt(self) -> super::operand_enums::ISrcDstFmt {
        super::operand_enums::ISrcDstFmt::from(
            (((self.0 >> 10) & 0x4) | ((self.0 >> 8) & 0x3)) as u8,
        )
    }
    #[inline(always)]
    #[must_use]
    pub fn i_src_fmt(self) -> super::operand_enums::ISrcDstFmt {
        super::operand_enums::ISrcDstFmt::from(
            (((self.0 >> 11) & 0x4) | ((self.0 >> 10) & 0x3)) as u8,
        )
    }
}

/// Decoded `InstI2iI` instruction.
#[derive(Clone, Copy)]
pub struct InstI2iI(u64);

impl InstI2iI {
    /// Creates a new decoder from a raw opcode word.
    #[inline(always)]
    #[must_use]
    pub const fn new(opcode: u64) -> Self {
        Self(opcode)
    }
    #[inline(always)]
    #[must_use]
    pub fn dest(self) -> u32 {
        (self.0 & 0xFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn imm20(self) -> u32 {
        (((self.0 >> 37) & 0x80000) | ((self.0 >> 20) & 0x7FFFF)) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn pred(self) -> u32 {
        ((self.0 >> 16) & 0x7) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn pred_inv(self) -> bool {
        (self.0 & 0x80000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn write_cc(self) -> bool {
        (self.0 & 0x800000000000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn sat(self) -> bool {
        (self.0 & 0x4000000000000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn abs_b(self) -> bool {
        (self.0 & 0x2000000000000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn neg_b(self) -> bool {
        (self.0 & 0x200000000000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn byte_sel(self) -> super::operand_enums::ByteSel {
        unsafe { core::mem::transmute(((self.0 >> 41) & 0x3) as u8) }
    }
    #[inline(always)]
    #[must_use]
    pub fn i_dst_fmt(self) -> super::operand_enums::ISrcDstFmt {
        super::operand_enums::ISrcDstFmt::from(
            (((self.0 >> 10) & 0x4) | ((self.0 >> 8) & 0x3)) as u8,
        )
    }
    #[inline(always)]
    #[must_use]
    pub fn i_src_fmt(self) -> super::operand_enums::ISrcDstFmt {
        super::operand_enums::ISrcDstFmt::from(
            (((self.0 >> 11) & 0x4) | ((self.0 >> 10) & 0x3)) as u8,
        )
    }
}

/// Decoded `InstI2iC` instruction.
#[derive(Clone, Copy)]
pub struct InstI2iC(u64);

impl InstI2iC {
    /// Creates a new decoder from a raw opcode word.
    #[inline(always)]
    #[must_use]
    pub const fn new(opcode: u64) -> Self {
        Self(opcode)
    }
    #[inline(always)]
    #[must_use]
    pub fn dest(self) -> u32 {
        (self.0 & 0xFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn cbuf_slot(self) -> u32 {
        ((self.0 >> 34) & 0x1F) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn cbuf_offset(self) -> u32 {
        ((self.0 >> 20) & 0x3FFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn pred(self) -> u32 {
        ((self.0 >> 16) & 0x7) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn pred_inv(self) -> bool {
        (self.0 & 0x80000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn write_cc(self) -> bool {
        (self.0 & 0x800000000000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn sat(self) -> bool {
        (self.0 & 0x4000000000000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn abs_b(self) -> bool {
        (self.0 & 0x2000000000000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn neg_b(self) -> bool {
        (self.0 & 0x200000000000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn byte_sel(self) -> super::operand_enums::ByteSel {
        unsafe { core::mem::transmute(((self.0 >> 41) & 0x3) as u8) }
    }
    #[inline(always)]
    #[must_use]
    pub fn i_dst_fmt(self) -> super::operand_enums::ISrcDstFmt {
        super::operand_enums::ISrcDstFmt::from(
            (((self.0 >> 10) & 0x4) | ((self.0 >> 8) & 0x3)) as u8,
        )
    }
    #[inline(always)]
    #[must_use]
    pub fn i_src_fmt(self) -> super::operand_enums::ISrcDstFmt {
        super::operand_enums::ISrcDstFmt::from(
            (((self.0 >> 11) & 0x4) | ((self.0 >> 10) & 0x3)) as u8,
        )
    }
}

/// Decoded `InstIaddR` instruction.
#[derive(Clone, Copy)]
pub struct InstIaddR(u64);

impl InstIaddR {
    /// Creates a new decoder from a raw opcode word.
    #[inline(always)]
    #[must_use]
    pub const fn new(opcode: u64) -> Self {
        Self(opcode)
    }
    #[inline(always)]
    #[must_use]
    pub fn dest(self) -> u32 {
        (self.0 & 0xFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn src_a(self) -> u32 {
        ((self.0 >> 8) & 0xFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn src_b(self) -> u32 {
        ((self.0 >> 20) & 0xFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn pred(self) -> u32 {
        ((self.0 >> 16) & 0x7) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn pred_inv(self) -> bool {
        (self.0 & 0x80000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn write_cc(self) -> bool {
        (self.0 & 0x800000000000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn sat(self) -> bool {
        (self.0 & 0x4000000000000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn avg_mode(self) -> super::operand_enums::AvgMode {
        unsafe { core::mem::transmute(((self.0 >> 48) & 0x3) as u8) }
    }
    #[inline(always)]
    #[must_use]
    pub fn x(self) -> bool {
        (self.0 & 0x80000000000) != 0
    }
}

/// Decoded `InstIaddI` instruction.
#[derive(Clone, Copy)]
pub struct InstIaddI(u64);

impl InstIaddI {
    /// Creates a new decoder from a raw opcode word.
    #[inline(always)]
    #[must_use]
    pub const fn new(opcode: u64) -> Self {
        Self(opcode)
    }
    #[inline(always)]
    #[must_use]
    pub fn dest(self) -> u32 {
        (self.0 & 0xFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn src_a(self) -> u32 {
        ((self.0 >> 8) & 0xFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn imm20(self) -> u32 {
        (((self.0 >> 37) & 0x80000) | ((self.0 >> 20) & 0x7FFFF)) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn pred(self) -> u32 {
        ((self.0 >> 16) & 0x7) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn pred_inv(self) -> bool {
        (self.0 & 0x80000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn write_cc(self) -> bool {
        (self.0 & 0x800000000000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn sat(self) -> bool {
        (self.0 & 0x4000000000000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn avg_mode(self) -> super::operand_enums::AvgMode {
        unsafe { core::mem::transmute(((self.0 >> 48) & 0x3) as u8) }
    }
    #[inline(always)]
    #[must_use]
    pub fn x(self) -> bool {
        (self.0 & 0x80000000000) != 0
    }
}

/// Decoded `InstIaddC` instruction.
#[derive(Clone, Copy)]
pub struct InstIaddC(u64);

impl InstIaddC {
    /// Creates a new decoder from a raw opcode word.
    #[inline(always)]
    #[must_use]
    pub const fn new(opcode: u64) -> Self {
        Self(opcode)
    }
    #[inline(always)]
    #[must_use]
    pub fn dest(self) -> u32 {
        (self.0 & 0xFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn src_a(self) -> u32 {
        ((self.0 >> 8) & 0xFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn cbuf_slot(self) -> u32 {
        ((self.0 >> 34) & 0x1F) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn cbuf_offset(self) -> u32 {
        ((self.0 >> 20) & 0x3FFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn pred(self) -> u32 {
        ((self.0 >> 16) & 0x7) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn pred_inv(self) -> bool {
        (self.0 & 0x80000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn write_cc(self) -> bool {
        (self.0 & 0x800000000000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn sat(self) -> bool {
        (self.0 & 0x4000000000000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn avg_mode(self) -> super::operand_enums::AvgMode {
        unsafe { core::mem::transmute(((self.0 >> 48) & 0x3) as u8) }
    }
    #[inline(always)]
    #[must_use]
    pub fn x(self) -> bool {
        (self.0 & 0x80000000000) != 0
    }
}

/// Decoded `InstIadd32i` instruction.
#[derive(Clone, Copy)]
pub struct InstIadd32i(u64);

impl InstIadd32i {
    /// Creates a new decoder from a raw opcode word.
    #[inline(always)]
    #[must_use]
    pub const fn new(opcode: u64) -> Self {
        Self(opcode)
    }
    #[inline(always)]
    #[must_use]
    pub fn dest(self) -> u32 {
        (self.0 & 0xFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn src_a(self) -> u32 {
        ((self.0 >> 8) & 0xFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn pred(self) -> u32 {
        ((self.0 >> 16) & 0x7) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn pred_inv(self) -> bool {
        (self.0 & 0x80000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn imm32(self) -> u32 {
        (self.0 >> 20) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn avg_mode(self) -> super::operand_enums::AvgMode {
        unsafe { core::mem::transmute(((self.0 >> 55) & 0x3) as u8) }
    }
    #[inline(always)]
    #[must_use]
    pub fn sat(self) -> bool {
        (self.0 & 0x40000000000000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn write_cc(self) -> bool {
        (self.0 & 0x10000000000000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn x(self) -> bool {
        (self.0 & 0x20000000000000) != 0
    }
}

/// Decoded `InstIadd3R` instruction.
#[derive(Clone, Copy)]
pub struct InstIadd3R(u64);

impl InstIadd3R {
    /// Creates a new decoder from a raw opcode word.
    #[inline(always)]
    #[must_use]
    pub const fn new(opcode: u64) -> Self {
        Self(opcode)
    }
    #[inline(always)]
    #[must_use]
    pub fn dest(self) -> u32 {
        (self.0 & 0xFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn src_a(self) -> u32 {
        ((self.0 >> 8) & 0xFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn src_b(self) -> u32 {
        ((self.0 >> 20) & 0xFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn src_c(self) -> u32 {
        ((self.0 >> 39) & 0xFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn pred(self) -> u32 {
        ((self.0 >> 16) & 0x7) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn pred_inv(self) -> bool {
        (self.0 & 0x80000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn write_cc(self) -> bool {
        (self.0 & 0x800000000000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn neg_a(self) -> bool {
        (self.0 & 0x8000000000000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn neg_b(self) -> bool {
        (self.0 & 0x4000000000000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn neg_c(self) -> bool {
        (self.0 & 0x2000000000000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn x(self) -> bool {
        (self.0 & 0x1000000000000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn lrs(self) -> super::operand_enums::Lrs {
        super::operand_enums::Lrs::from(((self.0 >> 37) & 0x3) as u8)
    }
    #[inline(always)]
    #[must_use]
    pub fn apart(self) -> super::operand_enums::HalfSelect {
        super::operand_enums::HalfSelect::from(((self.0 >> 35) & 0x3) as u8)
    }
    #[inline(always)]
    #[must_use]
    pub fn bpart(self) -> super::operand_enums::HalfSelect {
        super::operand_enums::HalfSelect::from(((self.0 >> 33) & 0x3) as u8)
    }
    #[inline(always)]
    #[must_use]
    pub fn cpart(self) -> super::operand_enums::HalfSelect {
        super::operand_enums::HalfSelect::from(((self.0 >> 31) & 0x3) as u8)
    }
}

/// Decoded `InstIadd3I` instruction.
#[derive(Clone, Copy)]
pub struct InstIadd3I(u64);

impl InstIadd3I {
    /// Creates a new decoder from a raw opcode word.
    #[inline(always)]
    #[must_use]
    pub const fn new(opcode: u64) -> Self {
        Self(opcode)
    }
    #[inline(always)]
    #[must_use]
    pub fn dest(self) -> u32 {
        (self.0 & 0xFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn src_a(self) -> u32 {
        ((self.0 >> 8) & 0xFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn imm20(self) -> u32 {
        (((self.0 >> 37) & 0x80000) | ((self.0 >> 20) & 0x7FFFF)) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn src_c(self) -> u32 {
        ((self.0 >> 39) & 0xFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn pred(self) -> u32 {
        ((self.0 >> 16) & 0x7) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn pred_inv(self) -> bool {
        (self.0 & 0x80000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn write_cc(self) -> bool {
        (self.0 & 0x800000000000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn neg_a(self) -> bool {
        (self.0 & 0x8000000000000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn neg_b(self) -> bool {
        (self.0 & 0x4000000000000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn neg_c(self) -> bool {
        (self.0 & 0x2000000000000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn x(self) -> bool {
        (self.0 & 0x1000000000000) != 0
    }
}

/// Decoded `InstIadd3C` instruction.
#[derive(Clone, Copy)]
pub struct InstIadd3C(u64);

impl InstIadd3C {
    /// Creates a new decoder from a raw opcode word.
    #[inline(always)]
    #[must_use]
    pub const fn new(opcode: u64) -> Self {
        Self(opcode)
    }
    #[inline(always)]
    #[must_use]
    pub fn dest(self) -> u32 {
        (self.0 & 0xFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn src_a(self) -> u32 {
        ((self.0 >> 8) & 0xFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn cbuf_slot(self) -> u32 {
        ((self.0 >> 34) & 0x1F) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn cbuf_offset(self) -> u32 {
        ((self.0 >> 20) & 0x3FFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn src_c(self) -> u32 {
        ((self.0 >> 39) & 0xFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn pred(self) -> u32 {
        ((self.0 >> 16) & 0x7) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn pred_inv(self) -> bool {
        (self.0 & 0x80000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn write_cc(self) -> bool {
        (self.0 & 0x800000000000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn neg_a(self) -> bool {
        (self.0 & 0x8000000000000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn neg_b(self) -> bool {
        (self.0 & 0x4000000000000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn neg_c(self) -> bool {
        (self.0 & 0x2000000000000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn x(self) -> bool {
        (self.0 & 0x1000000000000) != 0
    }
}

/// Decoded `InstIcmpR` instruction.
#[derive(Clone, Copy)]
pub struct InstIcmpR(u64);

impl InstIcmpR {
    /// Creates a new decoder from a raw opcode word.
    #[inline(always)]
    #[must_use]
    pub const fn new(opcode: u64) -> Self {
        Self(opcode)
    }
    #[inline(always)]
    #[must_use]
    pub fn dest(self) -> u32 {
        (self.0 & 0xFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn src_a(self) -> u32 {
        ((self.0 >> 8) & 0xFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn src_b(self) -> u32 {
        ((self.0 >> 20) & 0xFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn src_c(self) -> u32 {
        ((self.0 >> 39) & 0xFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn pred(self) -> u32 {
        ((self.0 >> 16) & 0x7) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn pred_inv(self) -> bool {
        (self.0 & 0x80000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn i_comp(self) -> super::operand_enums::IComp {
        unsafe { core::mem::transmute(((self.0 >> 49) & 0x7) as u8) }
    }
    #[inline(always)]
    #[must_use]
    pub fn signed(self) -> bool {
        (self.0 & 0x1000000000000) != 0
    }
}

/// Decoded `InstIcmpI` instruction.
#[derive(Clone, Copy)]
pub struct InstIcmpI(u64);

impl InstIcmpI {
    /// Creates a new decoder from a raw opcode word.
    #[inline(always)]
    #[must_use]
    pub const fn new(opcode: u64) -> Self {
        Self(opcode)
    }
    #[inline(always)]
    #[must_use]
    pub fn dest(self) -> u32 {
        (self.0 & 0xFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn src_a(self) -> u32 {
        ((self.0 >> 8) & 0xFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn imm20(self) -> u32 {
        (((self.0 >> 37) & 0x80000) | ((self.0 >> 20) & 0x7FFFF)) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn src_c(self) -> u32 {
        ((self.0 >> 39) & 0xFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn pred(self) -> u32 {
        ((self.0 >> 16) & 0x7) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn pred_inv(self) -> bool {
        (self.0 & 0x80000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn i_comp(self) -> super::operand_enums::IComp {
        unsafe { core::mem::transmute(((self.0 >> 49) & 0x7) as u8) }
    }
    #[inline(always)]
    #[must_use]
    pub fn signed(self) -> bool {
        (self.0 & 0x1000000000000) != 0
    }
}

/// Decoded `InstIcmpC` instruction.
#[derive(Clone, Copy)]
pub struct InstIcmpC(u64);

impl InstIcmpC {
    /// Creates a new decoder from a raw opcode word.
    #[inline(always)]
    #[must_use]
    pub const fn new(opcode: u64) -> Self {
        Self(opcode)
    }
    #[inline(always)]
    #[must_use]
    pub fn dest(self) -> u32 {
        (self.0 & 0xFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn src_a(self) -> u32 {
        ((self.0 >> 8) & 0xFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn cbuf_slot(self) -> u32 {
        ((self.0 >> 34) & 0x1F) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn cbuf_offset(self) -> u32 {
        ((self.0 >> 20) & 0x3FFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn src_c(self) -> u32 {
        ((self.0 >> 39) & 0xFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn pred(self) -> u32 {
        ((self.0 >> 16) & 0x7) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn pred_inv(self) -> bool {
        (self.0 & 0x80000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn i_comp(self) -> super::operand_enums::IComp {
        unsafe { core::mem::transmute(((self.0 >> 49) & 0x7) as u8) }
    }
    #[inline(always)]
    #[must_use]
    pub fn signed(self) -> bool {
        (self.0 & 0x1000000000000) != 0
    }
}

/// Decoded `InstIcmpRc` instruction.
#[derive(Clone, Copy)]
pub struct InstIcmpRc(u64);

impl InstIcmpRc {
    /// Creates a new decoder from a raw opcode word.
    #[inline(always)]
    #[must_use]
    pub const fn new(opcode: u64) -> Self {
        Self(opcode)
    }
    #[inline(always)]
    #[must_use]
    pub fn dest(self) -> u32 {
        (self.0 & 0xFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn src_a(self) -> u32 {
        ((self.0 >> 8) & 0xFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn src_c(self) -> u32 {
        ((self.0 >> 39) & 0xFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn cbuf_slot(self) -> u32 {
        ((self.0 >> 34) & 0x1F) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn cbuf_offset(self) -> u32 {
        ((self.0 >> 20) & 0x3FFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn pred(self) -> u32 {
        ((self.0 >> 16) & 0x7) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn pred_inv(self) -> bool {
        (self.0 & 0x80000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn i_comp(self) -> super::operand_enums::IComp {
        unsafe { core::mem::transmute(((self.0 >> 49) & 0x7) as u8) }
    }
    #[inline(always)]
    #[must_use]
    pub fn signed(self) -> bool {
        (self.0 & 0x1000000000000) != 0
    }
}

/// Decoded `InstIde` instruction.
#[derive(Clone, Copy)]
pub struct InstIde(u64);

impl InstIde {
    /// Creates a new decoder from a raw opcode word.
    #[inline(always)]
    #[must_use]
    pub const fn new(opcode: u64) -> Self {
        Self(opcode)
    }
    #[inline(always)]
    #[must_use]
    pub fn imm16(self) -> u32 {
        ((self.0 >> 20) & 0xFFFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn di(self) -> bool {
        (self.0 & 0x20) != 0
    }
}

/// Decoded `InstIdpR` instruction.
#[derive(Clone, Copy)]
pub struct InstIdpR(u64);

impl InstIdpR {
    /// Creates a new decoder from a raw opcode word.
    #[inline(always)]
    #[must_use]
    pub const fn new(opcode: u64) -> Self {
        Self(opcode)
    }
    #[inline(always)]
    #[must_use]
    pub fn dest(self) -> u32 {
        (self.0 & 0xFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn src_a(self) -> u32 {
        ((self.0 >> 8) & 0xFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn src_b(self) -> u32 {
        ((self.0 >> 20) & 0xFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn src_c(self) -> u32 {
        ((self.0 >> 39) & 0xFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn pred(self) -> u32 {
        ((self.0 >> 16) & 0x7) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn pred_inv(self) -> bool {
        (self.0 & 0x80000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn is_hi(self) -> bool {
        (self.0 & 0x4000000000000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn src_a_sign(self) -> bool {
        (self.0 & 0x2000000000000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn is_dp(self) -> bool {
        (self.0 & 0x1000000000000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn src_b_sign(self) -> bool {
        (self.0 & 0x800000000000) != 0
    }
}

/// Decoded `InstIdpC` instruction.
#[derive(Clone, Copy)]
pub struct InstIdpC(u64);

impl InstIdpC {
    /// Creates a new decoder from a raw opcode word.
    #[inline(always)]
    #[must_use]
    pub const fn new(opcode: u64) -> Self {
        Self(opcode)
    }
    #[inline(always)]
    #[must_use]
    pub fn dest(self) -> u32 {
        (self.0 & 0xFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn src_a(self) -> u32 {
        ((self.0 >> 8) & 0xFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn cbuf_slot(self) -> u32 {
        ((self.0 >> 34) & 0x1F) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn cbuf_offset(self) -> u32 {
        ((self.0 >> 20) & 0x3FFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn src_c(self) -> u32 {
        ((self.0 >> 39) & 0xFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn pred(self) -> u32 {
        ((self.0 >> 16) & 0x7) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn pred_inv(self) -> bool {
        (self.0 & 0x80000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn is_hi(self) -> bool {
        (self.0 & 0x4000000000000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn src_a_sign(self) -> bool {
        (self.0 & 0x2000000000000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn is_dp(self) -> bool {
        (self.0 & 0x1000000000000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn src_b_sign(self) -> bool {
        (self.0 & 0x800000000000) != 0
    }
}

/// Decoded `InstImadR` instruction.
#[derive(Clone, Copy)]
pub struct InstImadR(u64);

impl InstImadR {
    /// Creates a new decoder from a raw opcode word.
    #[inline(always)]
    #[must_use]
    pub const fn new(opcode: u64) -> Self {
        Self(opcode)
    }
    #[inline(always)]
    #[must_use]
    pub fn dest(self) -> u32 {
        (self.0 & 0xFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn src_a(self) -> u32 {
        ((self.0 >> 8) & 0xFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn src_b(self) -> u32 {
        ((self.0 >> 20) & 0xFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn src_c(self) -> u32 {
        ((self.0 >> 39) & 0xFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn pred(self) -> u32 {
        ((self.0 >> 16) & 0x7) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn pred_inv(self) -> bool {
        (self.0 & 0x80000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn write_cc(self) -> bool {
        (self.0 & 0x800000000000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn hilo(self) -> bool {
        (self.0 & 0x40000000000000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn b_signed(self) -> bool {
        (self.0 & 0x20000000000000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn avg_mode(self) -> super::operand_enums::AvgMode {
        unsafe { core::mem::transmute(((self.0 >> 51) & 0x3) as u8) }
    }
    #[inline(always)]
    #[must_use]
    pub fn sat(self) -> bool {
        (self.0 & 0x4000000000000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn x(self) -> bool {
        (self.0 & 0x2000000000000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn a_signed(self) -> bool {
        (self.0 & 0x1000000000000) != 0
    }
}

/// Decoded `InstImadI` instruction.
#[derive(Clone, Copy)]
pub struct InstImadI(u64);

impl InstImadI {
    /// Creates a new decoder from a raw opcode word.
    #[inline(always)]
    #[must_use]
    pub const fn new(opcode: u64) -> Self {
        Self(opcode)
    }
    #[inline(always)]
    #[must_use]
    pub fn dest(self) -> u32 {
        (self.0 & 0xFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn src_a(self) -> u32 {
        ((self.0 >> 8) & 0xFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn imm20(self) -> u32 {
        (((self.0 >> 37) & 0x80000) | ((self.0 >> 20) & 0x7FFFF)) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn src_c(self) -> u32 {
        ((self.0 >> 39) & 0xFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn pred(self) -> u32 {
        ((self.0 >> 16) & 0x7) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn pred_inv(self) -> bool {
        (self.0 & 0x80000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn write_cc(self) -> bool {
        (self.0 & 0x800000000000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn hilo(self) -> bool {
        (self.0 & 0x40000000000000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn b_signed(self) -> bool {
        (self.0 & 0x20000000000000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn avg_mode(self) -> super::operand_enums::AvgMode {
        unsafe { core::mem::transmute(((self.0 >> 51) & 0x3) as u8) }
    }
    #[inline(always)]
    #[must_use]
    pub fn sat(self) -> bool {
        (self.0 & 0x4000000000000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn x(self) -> bool {
        (self.0 & 0x2000000000000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn a_signed(self) -> bool {
        (self.0 & 0x1000000000000) != 0
    }
}

/// Decoded `InstImadC` instruction.
#[derive(Clone, Copy)]
pub struct InstImadC(u64);

impl InstImadC {
    /// Creates a new decoder from a raw opcode word.
    #[inline(always)]
    #[must_use]
    pub const fn new(opcode: u64) -> Self {
        Self(opcode)
    }
    #[inline(always)]
    #[must_use]
    pub fn dest(self) -> u32 {
        (self.0 & 0xFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn src_a(self) -> u32 {
        ((self.0 >> 8) & 0xFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn cbuf_slot(self) -> u32 {
        ((self.0 >> 34) & 0x1F) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn cbuf_offset(self) -> u32 {
        ((self.0 >> 20) & 0x3FFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn src_c(self) -> u32 {
        ((self.0 >> 39) & 0xFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn pred(self) -> u32 {
        ((self.0 >> 16) & 0x7) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn pred_inv(self) -> bool {
        (self.0 & 0x80000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn write_cc(self) -> bool {
        (self.0 & 0x800000000000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn hilo(self) -> bool {
        (self.0 & 0x40000000000000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn b_signed(self) -> bool {
        (self.0 & 0x20000000000000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn avg_mode(self) -> super::operand_enums::AvgMode {
        unsafe { core::mem::transmute(((self.0 >> 51) & 0x3) as u8) }
    }
    #[inline(always)]
    #[must_use]
    pub fn sat(self) -> bool {
        (self.0 & 0x4000000000000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn x(self) -> bool {
        (self.0 & 0x2000000000000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn a_signed(self) -> bool {
        (self.0 & 0x1000000000000) != 0
    }
}

/// Decoded `InstImadRc` instruction.
#[derive(Clone, Copy)]
pub struct InstImadRc(u64);

impl InstImadRc {
    /// Creates a new decoder from a raw opcode word.
    #[inline(always)]
    #[must_use]
    pub const fn new(opcode: u64) -> Self {
        Self(opcode)
    }
    #[inline(always)]
    #[must_use]
    pub fn dest(self) -> u32 {
        (self.0 & 0xFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn src_a(self) -> u32 {
        ((self.0 >> 8) & 0xFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn src_c(self) -> u32 {
        ((self.0 >> 39) & 0xFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn cbuf_slot(self) -> u32 {
        ((self.0 >> 34) & 0x1F) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn cbuf_offset(self) -> u32 {
        ((self.0 >> 20) & 0x3FFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn pred(self) -> u32 {
        ((self.0 >> 16) & 0x7) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn pred_inv(self) -> bool {
        (self.0 & 0x80000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn write_cc(self) -> bool {
        (self.0 & 0x800000000000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn hilo(self) -> bool {
        (self.0 & 0x40000000000000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn b_signed(self) -> bool {
        (self.0 & 0x20000000000000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn avg_mode(self) -> super::operand_enums::AvgMode {
        unsafe { core::mem::transmute(((self.0 >> 51) & 0x3) as u8) }
    }
    #[inline(always)]
    #[must_use]
    pub fn sat(self) -> bool {
        (self.0 & 0x4000000000000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn x(self) -> bool {
        (self.0 & 0x2000000000000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn a_signed(self) -> bool {
        (self.0 & 0x1000000000000) != 0
    }
}

/// Decoded `InstImad32i` instruction.
#[derive(Clone, Copy)]
pub struct InstImad32i(u64);

impl InstImad32i {
    /// Creates a new decoder from a raw opcode word.
    #[inline(always)]
    #[must_use]
    pub const fn new(opcode: u64) -> Self {
        Self(opcode)
    }
    #[inline(always)]
    #[must_use]
    pub fn dest(self) -> u32 {
        (self.0 & 0xFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn src_a(self) -> u32 {
        ((self.0 >> 8) & 0xFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn pred(self) -> u32 {
        ((self.0 >> 16) & 0x7) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn pred_inv(self) -> bool {
        (self.0 & 0x80000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn imm32(self) -> u32 {
        (self.0 >> 20) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn b_signed(self) -> bool {
        (self.0 & 0x200000000000000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn avg_mode(self) -> super::operand_enums::AvgMode {
        unsafe { core::mem::transmute(((self.0 >> 55) & 0x3) as u8) }
    }
    #[inline(always)]
    #[must_use]
    pub fn a_signed(self) -> bool {
        (self.0 & 0x40000000000000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn write_cc(self) -> bool {
        (self.0 & 0x10000000000000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn hilo(self) -> bool {
        (self.0 & 0x20000000000000) != 0
    }
}

/// Decoded `InstImadspR` instruction.
#[derive(Clone, Copy)]
pub struct InstImadspR(u64);

impl InstImadspR {
    /// Creates a new decoder from a raw opcode word.
    #[inline(always)]
    #[must_use]
    pub const fn new(opcode: u64) -> Self {
        Self(opcode)
    }
    #[inline(always)]
    #[must_use]
    pub fn dest(self) -> u32 {
        (self.0 & 0xFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn src_a(self) -> u32 {
        ((self.0 >> 8) & 0xFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn src_b(self) -> u32 {
        ((self.0 >> 20) & 0xFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn src_c(self) -> u32 {
        ((self.0 >> 39) & 0xFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn pred(self) -> u32 {
        ((self.0 >> 16) & 0x7) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn pred_inv(self) -> bool {
        (self.0 & 0x80000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn a_select(self) -> super::operand_enums::ImadspASelect {
        unsafe { core::mem::transmute(((self.0 >> 48) & 0x7) as u8) }
    }
    #[inline(always)]
    #[must_use]
    pub fn b_select(self) -> super::operand_enums::ImadspBSelect {
        unsafe { core::mem::transmute(((self.0 >> 53) & 0x3) as u8) }
    }
    #[inline(always)]
    #[must_use]
    pub fn c_select(self) -> super::operand_enums::ImadspASelect {
        unsafe { core::mem::transmute((((self.0 >> 50) & 0x6) | ((self.0 >> 48) & 0x1)) as u8) }
    }
}

/// Decoded `InstImadspI` instruction.
#[derive(Clone, Copy)]
pub struct InstImadspI(u64);

impl InstImadspI {
    /// Creates a new decoder from a raw opcode word.
    #[inline(always)]
    #[must_use]
    pub const fn new(opcode: u64) -> Self {
        Self(opcode)
    }
    #[inline(always)]
    #[must_use]
    pub fn dest(self) -> u32 {
        (self.0 & 0xFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn src_a(self) -> u32 {
        ((self.0 >> 8) & 0xFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn imm20(self) -> u32 {
        (((self.0 >> 37) & 0x80000) | ((self.0 >> 20) & 0x7FFFF)) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn src_c(self) -> u32 {
        ((self.0 >> 39) & 0xFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn pred(self) -> u32 {
        ((self.0 >> 16) & 0x7) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn pred_inv(self) -> bool {
        (self.0 & 0x80000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn a_select(self) -> super::operand_enums::ImadspASelect {
        unsafe { core::mem::transmute(((self.0 >> 48) & 0x7) as u8) }
    }
    #[inline(always)]
    #[must_use]
    pub fn b_select(self) -> super::operand_enums::ImadspBSelect {
        unsafe { core::mem::transmute(((self.0 >> 53) & 0x3) as u8) }
    }
    #[inline(always)]
    #[must_use]
    pub fn c_select(self) -> super::operand_enums::ImadspASelect {
        unsafe { core::mem::transmute((((self.0 >> 50) & 0x6) | ((self.0 >> 48) & 0x1)) as u8) }
    }
}

/// Decoded `InstImadspC` instruction.
#[derive(Clone, Copy)]
pub struct InstImadspC(u64);

impl InstImadspC {
    /// Creates a new decoder from a raw opcode word.
    #[inline(always)]
    #[must_use]
    pub const fn new(opcode: u64) -> Self {
        Self(opcode)
    }
    #[inline(always)]
    #[must_use]
    pub fn dest(self) -> u32 {
        (self.0 & 0xFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn src_a(self) -> u32 {
        ((self.0 >> 8) & 0xFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn cbuf_slot(self) -> u32 {
        ((self.0 >> 34) & 0x1F) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn cbuf_offset(self) -> u32 {
        ((self.0 >> 20) & 0x3FFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn src_c(self) -> u32 {
        ((self.0 >> 39) & 0xFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn pred(self) -> u32 {
        ((self.0 >> 16) & 0x7) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn pred_inv(self) -> bool {
        (self.0 & 0x80000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn a_select(self) -> super::operand_enums::ImadspASelect {
        unsafe { core::mem::transmute(((self.0 >> 48) & 0x7) as u8) }
    }
    #[inline(always)]
    #[must_use]
    pub fn b_select(self) -> super::operand_enums::ImadspBSelect {
        unsafe { core::mem::transmute(((self.0 >> 53) & 0x3) as u8) }
    }
    #[inline(always)]
    #[must_use]
    pub fn c_select(self) -> super::operand_enums::ImadspASelect {
        unsafe { core::mem::transmute((((self.0 >> 50) & 0x6) | ((self.0 >> 48) & 0x1)) as u8) }
    }
}

/// Decoded `InstImadspRc` instruction.
#[derive(Clone, Copy)]
pub struct InstImadspRc(u64);

impl InstImadspRc {
    /// Creates a new decoder from a raw opcode word.
    #[inline(always)]
    #[must_use]
    pub const fn new(opcode: u64) -> Self {
        Self(opcode)
    }
    #[inline(always)]
    #[must_use]
    pub fn dest(self) -> u32 {
        (self.0 & 0xFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn src_a(self) -> u32 {
        ((self.0 >> 8) & 0xFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn src_c(self) -> u32 {
        ((self.0 >> 39) & 0xFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn cbuf_slot(self) -> u32 {
        ((self.0 >> 34) & 0x1F) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn cbuf_offset(self) -> u32 {
        ((self.0 >> 20) & 0x3FFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn pred(self) -> u32 {
        ((self.0 >> 16) & 0x7) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn pred_inv(self) -> bool {
        (self.0 & 0x80000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn a_select(self) -> super::operand_enums::ImadspASelect {
        unsafe { core::mem::transmute(((self.0 >> 48) & 0x7) as u8) }
    }
    #[inline(always)]
    #[must_use]
    pub fn b_select(self) -> super::operand_enums::ImadspBSelect {
        unsafe { core::mem::transmute(((self.0 >> 53) & 0x3) as u8) }
    }
    #[inline(always)]
    #[must_use]
    pub fn c_select(self) -> super::operand_enums::ImadspASelect {
        unsafe { core::mem::transmute((((self.0 >> 50) & 0x6) | ((self.0 >> 48) & 0x1)) as u8) }
    }
}

/// Decoded `InstImnmxR` instruction.
#[derive(Clone, Copy)]
pub struct InstImnmxR(u64);

impl InstImnmxR {
    /// Creates a new decoder from a raw opcode word.
    #[inline(always)]
    #[must_use]
    pub const fn new(opcode: u64) -> Self {
        Self(opcode)
    }
    #[inline(always)]
    #[must_use]
    pub fn dest(self) -> u32 {
        (self.0 & 0xFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn src_a(self) -> u32 {
        ((self.0 >> 8) & 0xFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn src_b(self) -> u32 {
        ((self.0 >> 20) & 0xFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn pred(self) -> u32 {
        ((self.0 >> 16) & 0x7) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn pred_inv(self) -> bool {
        (self.0 & 0x80000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn write_cc(self) -> bool {
        (self.0 & 0x800000000000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn signed(self) -> bool {
        (self.0 & 0x1000000000000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn x_mode(self) -> super::operand_enums::XMode {
        super::operand_enums::XMode::from(((self.0 >> 43) & 0x3) as u8)
    }
    #[inline(always)]
    #[must_use]
    pub fn src_pred(self) -> u32 {
        ((self.0 >> 39) & 0x7) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn src_pred_inv(self) -> bool {
        (self.0 & 0x40000000000) != 0
    }
}

/// Decoded `InstImnmxI` instruction.
#[derive(Clone, Copy)]
pub struct InstImnmxI(u64);

impl InstImnmxI {
    /// Creates a new decoder from a raw opcode word.
    #[inline(always)]
    #[must_use]
    pub const fn new(opcode: u64) -> Self {
        Self(opcode)
    }
    #[inline(always)]
    #[must_use]
    pub fn dest(self) -> u32 {
        (self.0 & 0xFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn src_a(self) -> u32 {
        ((self.0 >> 8) & 0xFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn imm20(self) -> u32 {
        (((self.0 >> 37) & 0x80000) | ((self.0 >> 20) & 0x7FFFF)) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn pred(self) -> u32 {
        ((self.0 >> 16) & 0x7) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn pred_inv(self) -> bool {
        (self.0 & 0x80000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn write_cc(self) -> bool {
        (self.0 & 0x800000000000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn signed(self) -> bool {
        (self.0 & 0x1000000000000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn x_mode(self) -> super::operand_enums::XMode {
        super::operand_enums::XMode::from(((self.0 >> 43) & 0x3) as u8)
    }
    #[inline(always)]
    #[must_use]
    pub fn src_pred(self) -> u32 {
        ((self.0 >> 39) & 0x7) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn src_pred_inv(self) -> bool {
        (self.0 & 0x40000000000) != 0
    }
}

/// Decoded `InstImnmxC` instruction.
#[derive(Clone, Copy)]
pub struct InstImnmxC(u64);

impl InstImnmxC {
    /// Creates a new decoder from a raw opcode word.
    #[inline(always)]
    #[must_use]
    pub const fn new(opcode: u64) -> Self {
        Self(opcode)
    }
    #[inline(always)]
    #[must_use]
    pub fn dest(self) -> u32 {
        (self.0 & 0xFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn src_a(self) -> u32 {
        ((self.0 >> 8) & 0xFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn cbuf_slot(self) -> u32 {
        ((self.0 >> 34) & 0x1F) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn cbuf_offset(self) -> u32 {
        ((self.0 >> 20) & 0x3FFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn pred(self) -> u32 {
        ((self.0 >> 16) & 0x7) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn pred_inv(self) -> bool {
        (self.0 & 0x80000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn write_cc(self) -> bool {
        (self.0 & 0x800000000000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn signed(self) -> bool {
        (self.0 & 0x1000000000000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn x_mode(self) -> super::operand_enums::XMode {
        super::operand_enums::XMode::from(((self.0 >> 43) & 0x3) as u8)
    }
    #[inline(always)]
    #[must_use]
    pub fn src_pred(self) -> u32 {
        ((self.0 >> 39) & 0x7) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn src_pred_inv(self) -> bool {
        (self.0 & 0x40000000000) != 0
    }
}

/// Decoded `InstImulR` instruction.
#[derive(Clone, Copy)]
pub struct InstImulR(u64);

impl InstImulR {
    /// Creates a new decoder from a raw opcode word.
    #[inline(always)]
    #[must_use]
    pub const fn new(opcode: u64) -> Self {
        Self(opcode)
    }
    #[inline(always)]
    #[must_use]
    pub fn dest(self) -> u32 {
        (self.0 & 0xFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn src_a(self) -> u32 {
        ((self.0 >> 8) & 0xFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn src_b(self) -> u32 {
        ((self.0 >> 20) & 0xFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn pred(self) -> u32 {
        ((self.0 >> 16) & 0x7) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn pred_inv(self) -> bool {
        (self.0 & 0x80000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn write_cc(self) -> bool {
        (self.0 & 0x800000000000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn a_signed(self) -> bool {
        (self.0 & 0x10000000000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn b_signed(self) -> bool {
        (self.0 & 0x20000000000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn hilo(self) -> bool {
        (self.0 & 0x8000000000) != 0
    }
}

/// Decoded `InstImulI` instruction.
#[derive(Clone, Copy)]
pub struct InstImulI(u64);

impl InstImulI {
    /// Creates a new decoder from a raw opcode word.
    #[inline(always)]
    #[must_use]
    pub const fn new(opcode: u64) -> Self {
        Self(opcode)
    }
    #[inline(always)]
    #[must_use]
    pub fn dest(self) -> u32 {
        (self.0 & 0xFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn src_a(self) -> u32 {
        ((self.0 >> 8) & 0xFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn imm20(self) -> u32 {
        (((self.0 >> 37) & 0x80000) | ((self.0 >> 20) & 0x7FFFF)) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn pred(self) -> u32 {
        ((self.0 >> 16) & 0x7) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn pred_inv(self) -> bool {
        (self.0 & 0x80000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn write_cc(self) -> bool {
        (self.0 & 0x800000000000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn a_signed(self) -> bool {
        (self.0 & 0x10000000000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn b_signed(self) -> bool {
        (self.0 & 0x20000000000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn hilo(self) -> bool {
        (self.0 & 0x8000000000) != 0
    }
}

/// Decoded `InstImulC` instruction.
#[derive(Clone, Copy)]
pub struct InstImulC(u64);

impl InstImulC {
    /// Creates a new decoder from a raw opcode word.
    #[inline(always)]
    #[must_use]
    pub const fn new(opcode: u64) -> Self {
        Self(opcode)
    }
    #[inline(always)]
    #[must_use]
    pub fn dest(self) -> u32 {
        (self.0 & 0xFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn src_a(self) -> u32 {
        ((self.0 >> 8) & 0xFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn cbuf_slot(self) -> u32 {
        ((self.0 >> 34) & 0x1F) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn cbuf_offset(self) -> u32 {
        ((self.0 >> 20) & 0x3FFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn pred(self) -> u32 {
        ((self.0 >> 16) & 0x7) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn pred_inv(self) -> bool {
        (self.0 & 0x80000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn write_cc(self) -> bool {
        (self.0 & 0x800000000000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn a_signed(self) -> bool {
        (self.0 & 0x10000000000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn b_signed(self) -> bool {
        (self.0 & 0x20000000000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn hilo(self) -> bool {
        (self.0 & 0x8000000000) != 0
    }
}

/// Decoded `InstImul32i` instruction.
#[derive(Clone, Copy)]
pub struct InstImul32i(u64);

impl InstImul32i {
    /// Creates a new decoder from a raw opcode word.
    #[inline(always)]
    #[must_use]
    pub const fn new(opcode: u64) -> Self {
        Self(opcode)
    }
    #[inline(always)]
    #[must_use]
    pub fn dest(self) -> u32 {
        (self.0 & 0xFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn src_a(self) -> u32 {
        ((self.0 >> 8) & 0xFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn pred(self) -> u32 {
        ((self.0 >> 16) & 0x7) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn pred_inv(self) -> bool {
        (self.0 & 0x80000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn imm32(self) -> u32 {
        (self.0 >> 20) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn a_signed(self) -> bool {
        (self.0 & 0x40000000000000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn b_signed(self) -> bool {
        (self.0 & 0x80000000000000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn hilo(self) -> bool {
        (self.0 & 0x20000000000000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn write_cc(self) -> bool {
        (self.0 & 0x10000000000000) != 0
    }
}

/// Decoded `InstIpa` instruction.
#[derive(Clone, Copy)]
pub struct InstIpa(u64);

impl InstIpa {
    /// Creates a new decoder from a raw opcode word.
    #[inline(always)]
    #[must_use]
    pub const fn new(opcode: u64) -> Self {
        Self(opcode)
    }
    #[inline(always)]
    #[must_use]
    pub fn dest(self) -> u32 {
        (self.0 & 0xFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn src_a(self) -> u32 {
        ((self.0 >> 8) & 0xFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn src_b(self) -> u32 {
        ((self.0 >> 20) & 0xFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn src_c(self) -> u32 {
        ((self.0 >> 39) & 0xFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn pred(self) -> u32 {
        ((self.0 >> 16) & 0x7) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn pred_inv(self) -> bool {
        (self.0 & 0x80000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn ipa_op(self) -> super::operand_enums::IpaOp {
        unsafe { core::mem::transmute(((self.0 >> 54) & 0x3) as u8) }
    }
    #[inline(always)]
    #[must_use]
    pub fn msi(self) -> u32 {
        ((self.0 >> 52) & 0x3) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn sat(self) -> bool {
        (self.0 & 0x8000000000000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn idx(self) -> bool {
        (self.0 & 0x4000000000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn imm10(self) -> u32 {
        ((self.0 >> 28) & 0x3FF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn src_pred(self) -> u32 {
        ((self.0 >> 47) & 0x7) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn src_pred_inv(self) -> bool {
        (self.0 & 0x4000000000000) != 0
    }
}

/// Decoded `InstIsberd` instruction.
#[derive(Clone, Copy)]
pub struct InstIsberd(u64);

impl InstIsberd {
    /// Creates a new decoder from a raw opcode word.
    #[inline(always)]
    #[must_use]
    pub const fn new(opcode: u64) -> Self {
        Self(opcode)
    }
    #[inline(always)]
    #[must_use]
    pub fn dest(self) -> u32 {
        (self.0 & 0xFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn src_a(self) -> u32 {
        ((self.0 >> 8) & 0xFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn pred(self) -> u32 {
        ((self.0 >> 16) & 0x7) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn pred_inv(self) -> bool {
        (self.0 & 0x80000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn al_size(self) -> super::operand_enums::AlSize {
        unsafe { core::mem::transmute(((self.0 >> 47) & 0x3) as u8) }
    }
    #[inline(always)]
    #[must_use]
    pub fn i_base(self) -> super::operand_enums::IBase {
        super::operand_enums::IBase::from(((self.0 >> 33) & 0x3) as u8)
    }
    #[inline(always)]
    #[must_use]
    pub fn o(self) -> bool {
        (self.0 & 0x100000000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn p(self) -> bool {
        (self.0 & 0x80000000) != 0
    }
}

/// Decoded `InstIscaddR` instruction.
#[derive(Clone, Copy)]
pub struct InstIscaddR(u64);

impl InstIscaddR {
    /// Creates a new decoder from a raw opcode word.
    #[inline(always)]
    #[must_use]
    pub const fn new(opcode: u64) -> Self {
        Self(opcode)
    }
    #[inline(always)]
    #[must_use]
    pub fn dest(self) -> u32 {
        (self.0 & 0xFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn src_a(self) -> u32 {
        ((self.0 >> 8) & 0xFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn src_b(self) -> u32 {
        ((self.0 >> 20) & 0xFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn pred(self) -> u32 {
        ((self.0 >> 16) & 0x7) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn pred_inv(self) -> bool {
        (self.0 & 0x80000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn write_cc(self) -> bool {
        (self.0 & 0x800000000000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn imm5(self) -> u32 {
        ((self.0 >> 39) & 0x1F) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn avg_mode(self) -> super::operand_enums::AvgMode {
        unsafe { core::mem::transmute(((self.0 >> 48) & 0x3) as u8) }
    }
}

/// Decoded `InstIscaddI` instruction.
#[derive(Clone, Copy)]
pub struct InstIscaddI(u64);

impl InstIscaddI {
    /// Creates a new decoder from a raw opcode word.
    #[inline(always)]
    #[must_use]
    pub const fn new(opcode: u64) -> Self {
        Self(opcode)
    }
    #[inline(always)]
    #[must_use]
    pub fn dest(self) -> u32 {
        (self.0 & 0xFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn src_a(self) -> u32 {
        ((self.0 >> 8) & 0xFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn imm20(self) -> u32 {
        (((self.0 >> 37) & 0x80000) | ((self.0 >> 20) & 0x7FFFF)) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn pred(self) -> u32 {
        ((self.0 >> 16) & 0x7) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn pred_inv(self) -> bool {
        (self.0 & 0x80000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn write_cc(self) -> bool {
        (self.0 & 0x800000000000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn imm5(self) -> u32 {
        ((self.0 >> 39) & 0x1F) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn avg_mode(self) -> super::operand_enums::AvgMode {
        unsafe { core::mem::transmute(((self.0 >> 48) & 0x3) as u8) }
    }
}

/// Decoded `InstIscaddC` instruction.
#[derive(Clone, Copy)]
pub struct InstIscaddC(u64);

impl InstIscaddC {
    /// Creates a new decoder from a raw opcode word.
    #[inline(always)]
    #[must_use]
    pub const fn new(opcode: u64) -> Self {
        Self(opcode)
    }
    #[inline(always)]
    #[must_use]
    pub fn dest(self) -> u32 {
        (self.0 & 0xFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn src_a(self) -> u32 {
        ((self.0 >> 8) & 0xFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn cbuf_slot(self) -> u32 {
        ((self.0 >> 34) & 0x1F) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn cbuf_offset(self) -> u32 {
        ((self.0 >> 20) & 0x3FFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn pred(self) -> u32 {
        ((self.0 >> 16) & 0x7) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn pred_inv(self) -> bool {
        (self.0 & 0x80000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn write_cc(self) -> bool {
        (self.0 & 0x800000000000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn imm5(self) -> u32 {
        ((self.0 >> 39) & 0x1F) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn avg_mode(self) -> super::operand_enums::AvgMode {
        unsafe { core::mem::transmute(((self.0 >> 48) & 0x3) as u8) }
    }
}

/// Decoded `InstIscadd32i` instruction.
#[derive(Clone, Copy)]
pub struct InstIscadd32i(u64);

impl InstIscadd32i {
    /// Creates a new decoder from a raw opcode word.
    #[inline(always)]
    #[must_use]
    pub const fn new(opcode: u64) -> Self {
        Self(opcode)
    }
    #[inline(always)]
    #[must_use]
    pub fn dest(self) -> u32 {
        (self.0 & 0xFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn src_a(self) -> u32 {
        ((self.0 >> 8) & 0xFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn pred(self) -> u32 {
        ((self.0 >> 16) & 0x7) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn pred_inv(self) -> bool {
        (self.0 & 0x80000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn imm32(self) -> u32 {
        (self.0 >> 20) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn write_cc(self) -> bool {
        (self.0 & 0x10000000000000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn imm5(self) -> u32 {
        ((self.0 >> 53) & 0x1F) as u32
    }
}

/// Decoded `InstIsetR` instruction.
#[derive(Clone, Copy)]
pub struct InstIsetR(u64);

impl InstIsetR {
    /// Creates a new decoder from a raw opcode word.
    #[inline(always)]
    #[must_use]
    pub const fn new(opcode: u64) -> Self {
        Self(opcode)
    }
    #[inline(always)]
    #[must_use]
    pub fn dest(self) -> u32 {
        (self.0 & 0xFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn src_a(self) -> u32 {
        ((self.0 >> 8) & 0xFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn src_b(self) -> u32 {
        ((self.0 >> 20) & 0xFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn pred(self) -> u32 {
        ((self.0 >> 16) & 0x7) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn pred_inv(self) -> bool {
        (self.0 & 0x80000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn write_cc(self) -> bool {
        (self.0 & 0x800000000000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn i_comp(self) -> super::operand_enums::IComp {
        unsafe { core::mem::transmute(((self.0 >> 49) & 0x7) as u8) }
    }
    #[inline(always)]
    #[must_use]
    pub fn signed(self) -> bool {
        (self.0 & 0x1000000000000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn src_pred(self) -> u32 {
        ((self.0 >> 39) & 0x7) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn src_pred_inv(self) -> bool {
        (self.0 & 0x40000000000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn b_val(self) -> bool {
        (self.0 & 0x100000000000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn bop(self) -> super::operand_enums::BoolOp {
        super::operand_enums::BoolOp::from(((self.0 >> 45) & 0x3) as u8)
    }
    #[inline(always)]
    #[must_use]
    pub fn x(self) -> bool {
        (self.0 & 0x80000000000) != 0
    }
}

/// Decoded `InstIsetI` instruction.
#[derive(Clone, Copy)]
pub struct InstIsetI(u64);

impl InstIsetI {
    /// Creates a new decoder from a raw opcode word.
    #[inline(always)]
    #[must_use]
    pub const fn new(opcode: u64) -> Self {
        Self(opcode)
    }
    #[inline(always)]
    #[must_use]
    pub fn dest(self) -> u32 {
        (self.0 & 0xFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn src_a(self) -> u32 {
        ((self.0 >> 8) & 0xFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn imm20(self) -> u32 {
        (((self.0 >> 37) & 0x80000) | ((self.0 >> 20) & 0x7FFFF)) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn pred(self) -> u32 {
        ((self.0 >> 16) & 0x7) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn pred_inv(self) -> bool {
        (self.0 & 0x80000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn write_cc(self) -> bool {
        (self.0 & 0x800000000000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn i_comp(self) -> super::operand_enums::IComp {
        unsafe { core::mem::transmute(((self.0 >> 49) & 0x7) as u8) }
    }
    #[inline(always)]
    #[must_use]
    pub fn signed(self) -> bool {
        (self.0 & 0x1000000000000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn src_pred(self) -> u32 {
        ((self.0 >> 39) & 0x7) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn src_pred_inv(self) -> bool {
        (self.0 & 0x40000000000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn b_val(self) -> bool {
        (self.0 & 0x100000000000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn bop(self) -> super::operand_enums::BoolOp {
        super::operand_enums::BoolOp::from(((self.0 >> 45) & 0x3) as u8)
    }
    #[inline(always)]
    #[must_use]
    pub fn x(self) -> bool {
        (self.0 & 0x80000000000) != 0
    }
}

/// Decoded `InstIsetC` instruction.
#[derive(Clone, Copy)]
pub struct InstIsetC(u64);

impl InstIsetC {
    /// Creates a new decoder from a raw opcode word.
    #[inline(always)]
    #[must_use]
    pub const fn new(opcode: u64) -> Self {
        Self(opcode)
    }
    #[inline(always)]
    #[must_use]
    pub fn dest(self) -> u32 {
        (self.0 & 0xFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn src_a(self) -> u32 {
        ((self.0 >> 8) & 0xFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn cbuf_slot(self) -> u32 {
        ((self.0 >> 34) & 0x1F) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn cbuf_offset(self) -> u32 {
        ((self.0 >> 20) & 0x3FFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn pred(self) -> u32 {
        ((self.0 >> 16) & 0x7) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn pred_inv(self) -> bool {
        (self.0 & 0x80000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn write_cc(self) -> bool {
        (self.0 & 0x800000000000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn i_comp(self) -> super::operand_enums::IComp {
        unsafe { core::mem::transmute(((self.0 >> 49) & 0x7) as u8) }
    }
    #[inline(always)]
    #[must_use]
    pub fn signed(self) -> bool {
        (self.0 & 0x1000000000000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn src_pred(self) -> u32 {
        ((self.0 >> 39) & 0x7) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn src_pred_inv(self) -> bool {
        (self.0 & 0x40000000000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn b_val(self) -> bool {
        (self.0 & 0x100000000000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn bop(self) -> super::operand_enums::BoolOp {
        super::operand_enums::BoolOp::from(((self.0 >> 45) & 0x3) as u8)
    }
    #[inline(always)]
    #[must_use]
    pub fn x(self) -> bool {
        (self.0 & 0x80000000000) != 0
    }
}

/// Decoded `InstIsetpR` instruction.
#[derive(Clone, Copy)]
pub struct InstIsetpR(u64);

impl InstIsetpR {
    /// Creates a new decoder from a raw opcode word.
    #[inline(always)]
    #[must_use]
    pub const fn new(opcode: u64) -> Self {
        Self(opcode)
    }
    #[inline(always)]
    #[must_use]
    pub fn src_a(self) -> u32 {
        ((self.0 >> 8) & 0xFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn src_b(self) -> u32 {
        ((self.0 >> 20) & 0xFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn pred(self) -> u32 {
        ((self.0 >> 16) & 0x7) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn pred_inv(self) -> bool {
        (self.0 & 0x80000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn i_comp(self) -> super::operand_enums::IComp {
        unsafe { core::mem::transmute(((self.0 >> 49) & 0x7) as u8) }
    }
    #[inline(always)]
    #[must_use]
    pub fn signed(self) -> bool {
        (self.0 & 0x1000000000000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn bop(self) -> super::operand_enums::BoolOp {
        super::operand_enums::BoolOp::from(((self.0 >> 45) & 0x3) as u8)
    }
    #[inline(always)]
    #[must_use]
    pub fn x(self) -> bool {
        (self.0 & 0x80000000000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn src_pred(self) -> u32 {
        ((self.0 >> 39) & 0x7) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn src_pred_inv(self) -> bool {
        (self.0 & 0x40000000000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn dest_pred(self) -> u32 {
        ((self.0 >> 3) & 0x7) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn dest_pred_inv(self) -> u32 {
        (self.0 & 0x7) as u32
    }
}

/// Decoded `InstIsetpI` instruction.
#[derive(Clone, Copy)]
pub struct InstIsetpI(u64);

impl InstIsetpI {
    /// Creates a new decoder from a raw opcode word.
    #[inline(always)]
    #[must_use]
    pub const fn new(opcode: u64) -> Self {
        Self(opcode)
    }
    #[inline(always)]
    #[must_use]
    pub fn src_a(self) -> u32 {
        ((self.0 >> 8) & 0xFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn imm20(self) -> u32 {
        (((self.0 >> 37) & 0x80000) | ((self.0 >> 20) & 0x7FFFF)) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn pred(self) -> u32 {
        ((self.0 >> 16) & 0x7) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn pred_inv(self) -> bool {
        (self.0 & 0x80000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn i_comp(self) -> super::operand_enums::IComp {
        unsafe { core::mem::transmute(((self.0 >> 49) & 0x7) as u8) }
    }
    #[inline(always)]
    #[must_use]
    pub fn signed(self) -> bool {
        (self.0 & 0x1000000000000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn bop(self) -> super::operand_enums::BoolOp {
        super::operand_enums::BoolOp::from(((self.0 >> 45) & 0x3) as u8)
    }
    #[inline(always)]
    #[must_use]
    pub fn x(self) -> bool {
        (self.0 & 0x80000000000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn src_pred(self) -> u32 {
        ((self.0 >> 39) & 0x7) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn src_pred_inv(self) -> bool {
        (self.0 & 0x40000000000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn dest_pred(self) -> u32 {
        ((self.0 >> 3) & 0x7) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn dest_pred_inv(self) -> u32 {
        (self.0 & 0x7) as u32
    }
}

/// Decoded `InstIsetpC` instruction.
#[derive(Clone, Copy)]
pub struct InstIsetpC(u64);

impl InstIsetpC {
    /// Creates a new decoder from a raw opcode word.
    #[inline(always)]
    #[must_use]
    pub const fn new(opcode: u64) -> Self {
        Self(opcode)
    }
    #[inline(always)]
    #[must_use]
    pub fn src_a(self) -> u32 {
        ((self.0 >> 8) & 0xFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn cbuf_slot(self) -> u32 {
        ((self.0 >> 34) & 0x1F) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn cbuf_offset(self) -> u32 {
        ((self.0 >> 20) & 0x3FFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn pred(self) -> u32 {
        ((self.0 >> 16) & 0x7) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn pred_inv(self) -> bool {
        (self.0 & 0x80000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn i_comp(self) -> super::operand_enums::IComp {
        unsafe { core::mem::transmute(((self.0 >> 49) & 0x7) as u8) }
    }
    #[inline(always)]
    #[must_use]
    pub fn signed(self) -> bool {
        (self.0 & 0x1000000000000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn bop(self) -> super::operand_enums::BoolOp {
        super::operand_enums::BoolOp::from(((self.0 >> 45) & 0x3) as u8)
    }
    #[inline(always)]
    #[must_use]
    pub fn x(self) -> bool {
        (self.0 & 0x80000000000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn src_pred(self) -> u32 {
        ((self.0 >> 39) & 0x7) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn src_pred_inv(self) -> bool {
        (self.0 & 0x40000000000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn dest_pred(self) -> u32 {
        ((self.0 >> 3) & 0x7) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn dest_pred_inv(self) -> u32 {
        (self.0 & 0x7) as u32
    }
}

/// Decoded `InstJcal` instruction.
#[derive(Clone, Copy)]
pub struct InstJcal(u64);

impl InstJcal {
    /// Creates a new decoder from a raw opcode word.
    #[inline(always)]
    #[must_use]
    pub const fn new(opcode: u64) -> Self {
        Self(opcode)
    }
    #[inline(always)]
    #[must_use]
    pub fn imm32(self) -> u32 {
        (self.0 >> 20) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn ca(self) -> bool {
        (self.0 & 0x20) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn inc(self) -> bool {
        (self.0 & 0x40) != 0
    }
}

/// Decoded `InstJmp` instruction.
#[derive(Clone, Copy)]
pub struct InstJmp(u64);

impl InstJmp {
    /// Creates a new decoder from a raw opcode word.
    #[inline(always)]
    #[must_use]
    pub const fn new(opcode: u64) -> Self {
        Self(opcode)
    }
    #[inline(always)]
    #[must_use]
    pub fn src_a(self) -> u32 {
        ((self.0 >> 8) & 0xFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn pred(self) -> u32 {
        ((self.0 >> 16) & 0x7) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn pred_inv(self) -> bool {
        (self.0 & 0x80000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn ccc(self) -> super::operand_enums::Ccc {
        unsafe { core::mem::transmute((self.0 & 0x1F) as u8) }
    }
    #[inline(always)]
    #[must_use]
    pub fn ca(self) -> bool {
        (self.0 & 0x20) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn imm32(self) -> u32 {
        (self.0 >> 20) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn lmt(self) -> bool {
        (self.0 & 0x40) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn u(self) -> bool {
        (self.0 & 0x80) != 0
    }
}

/// Decoded `InstJmx` instruction.
#[derive(Clone, Copy)]
pub struct InstJmx(u64);

impl InstJmx {
    /// Creates a new decoder from a raw opcode word.
    #[inline(always)]
    #[must_use]
    pub const fn new(opcode: u64) -> Self {
        Self(opcode)
    }
    #[inline(always)]
    #[must_use]
    pub fn src_a(self) -> u32 {
        ((self.0 >> 8) & 0xFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn pred(self) -> u32 {
        ((self.0 >> 16) & 0x7) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn pred_inv(self) -> bool {
        (self.0 & 0x80000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn ccc(self) -> super::operand_enums::Ccc {
        unsafe { core::mem::transmute((self.0 & 0x1F) as u8) }
    }
    #[inline(always)]
    #[must_use]
    pub fn ca(self) -> bool {
        (self.0 & 0x20) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn imm32(self) -> u32 {
        (self.0 >> 20) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn lmt(self) -> bool {
        (self.0 & 0x40) != 0
    }
}

/// Decoded `InstKil` instruction.
#[derive(Clone, Copy)]
pub struct InstKil(u64);

impl InstKil {
    /// Creates a new decoder from a raw opcode word.
    #[inline(always)]
    #[must_use]
    pub const fn new(opcode: u64) -> Self {
        Self(opcode)
    }
    #[inline(always)]
    #[must_use]
    pub fn pred(self) -> u32 {
        ((self.0 >> 16) & 0x7) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn pred_inv(self) -> bool {
        (self.0 & 0x80000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn ccc(self) -> super::operand_enums::Ccc {
        unsafe { core::mem::transmute((self.0 & 0x1F) as u8) }
    }
}

/// Decoded `InstLd` instruction.
#[derive(Clone, Copy)]
pub struct InstLd(u64);

impl InstLd {
    /// Creates a new decoder from a raw opcode word.
    #[inline(always)]
    #[must_use]
    pub const fn new(opcode: u64) -> Self {
        Self(opcode)
    }
    #[inline(always)]
    #[must_use]
    pub fn dest(self) -> u32 {
        (self.0 & 0xFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn src_a(self) -> u32 {
        ((self.0 >> 8) & 0xFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn pred(self) -> u32 {
        ((self.0 >> 16) & 0x7) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn pred_inv(self) -> bool {
        (self.0 & 0x80000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn src_pred(self) -> u32 {
        ((self.0 >> 58) & 0x7) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn cache_op(self) -> super::operand_enums::CacheOpLd {
        unsafe { core::mem::transmute(((self.0 >> 56) & 0x3) as u8) }
    }
    #[inline(always)]
    #[must_use]
    pub fn ls_size(self) -> super::operand_enums::LsSize {
        unsafe { core::mem::transmute(((self.0 >> 53) & 0x7) as u8) }
    }
    #[inline(always)]
    #[must_use]
    pub fn e(self) -> bool {
        (self.0 & 0x10000000000000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn imm32(self) -> u32 {
        (self.0 >> 20) as u32
    }
}

/// Decoded `InstLdc` instruction.
#[derive(Clone, Copy)]
pub struct InstLdc(u64);

impl InstLdc {
    /// Creates a new decoder from a raw opcode word.
    #[inline(always)]
    #[must_use]
    pub const fn new(opcode: u64) -> Self {
        Self(opcode)
    }
    #[inline(always)]
    #[must_use]
    pub fn dest(self) -> u32 {
        (self.0 & 0xFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn src_a(self) -> u32 {
        ((self.0 >> 8) & 0xFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn pred(self) -> u32 {
        ((self.0 >> 16) & 0x7) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn pred_inv(self) -> bool {
        (self.0 & 0x80000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn ls_size(self) -> super::operand_enums::LsSize2 {
        super::operand_enums::LsSize2::from(((self.0 >> 48) & 0x7) as u8)
    }
    #[inline(always)]
    #[must_use]
    pub fn address_mode(self) -> super::operand_enums::AddressMode {
        unsafe { core::mem::transmute(((self.0 >> 44) & 0x3) as u8) }
    }
    #[inline(always)]
    #[must_use]
    pub fn cbuf_slot(self) -> u32 {
        ((self.0 >> 36) & 0x1F) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn cbuf_offset(self) -> u32 {
        ((self.0 >> 20) & 0xFFFF) as u32
    }
}

/// Decoded `InstLdg` instruction.
#[derive(Clone, Copy)]
pub struct InstLdg(u64);

impl InstLdg {
    /// Creates a new decoder from a raw opcode word.
    #[inline(always)]
    #[must_use]
    pub const fn new(opcode: u64) -> Self {
        Self(opcode)
    }
    #[inline(always)]
    #[must_use]
    pub fn dest(self) -> u32 {
        (self.0 & 0xFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn src_a(self) -> u32 {
        ((self.0 >> 8) & 0xFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn pred(self) -> u32 {
        ((self.0 >> 16) & 0x7) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn pred_inv(self) -> bool {
        (self.0 & 0x80000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn ls_size(self) -> super::operand_enums::LsSize {
        unsafe { core::mem::transmute(((self.0 >> 48) & 0x7) as u8) }
    }
    #[inline(always)]
    #[must_use]
    pub fn cache_op(self) -> super::operand_enums::CacheOpLd {
        unsafe { core::mem::transmute(((self.0 >> 46) & 0x3) as u8) }
    }
    #[inline(always)]
    #[must_use]
    pub fn e(self) -> bool {
        (self.0 & 0x200000000000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn imm24(self) -> u32 {
        ((self.0 >> 20) & 0xFFFFFF) as u32
    }
}

/// Decoded `InstLdl` instruction.
#[derive(Clone, Copy)]
pub struct InstLdl(u64);

impl InstLdl {
    /// Creates a new decoder from a raw opcode word.
    #[inline(always)]
    #[must_use]
    pub const fn new(opcode: u64) -> Self {
        Self(opcode)
    }
    #[inline(always)]
    #[must_use]
    pub fn dest(self) -> u32 {
        (self.0 & 0xFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn src_a(self) -> u32 {
        ((self.0 >> 8) & 0xFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn pred(self) -> u32 {
        ((self.0 >> 16) & 0x7) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn pred_inv(self) -> bool {
        (self.0 & 0x80000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn ls_size(self) -> super::operand_enums::LsSize2 {
        super::operand_enums::LsSize2::from(((self.0 >> 48) & 0x7) as u8)
    }
    #[inline(always)]
    #[must_use]
    pub fn cache_op(self) -> super::operand_enums::CacheOp2 {
        super::operand_enums::CacheOp2::from(((self.0 >> 44) & 0x3) as u8)
    }
    #[inline(always)]
    #[must_use]
    pub fn imm24(self) -> u32 {
        ((self.0 >> 20) & 0xFFFFFF) as u32
    }
}

/// Decoded `InstLds` instruction.
#[derive(Clone, Copy)]
pub struct InstLds(u64);

impl InstLds {
    /// Creates a new decoder from a raw opcode word.
    #[inline(always)]
    #[must_use]
    pub const fn new(opcode: u64) -> Self {
        Self(opcode)
    }
    #[inline(always)]
    #[must_use]
    pub fn dest(self) -> u32 {
        (self.0 & 0xFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn src_a(self) -> u32 {
        ((self.0 >> 8) & 0xFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn pred(self) -> u32 {
        ((self.0 >> 16) & 0x7) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn pred_inv(self) -> bool {
        (self.0 & 0x80000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn ls_size(self) -> super::operand_enums::LsSize2 {
        super::operand_enums::LsSize2::from(((self.0 >> 48) & 0x7) as u8)
    }
    #[inline(always)]
    #[must_use]
    pub fn u(self) -> bool {
        (self.0 & 0x100000000000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn imm24(self) -> u32 {
        ((self.0 >> 20) & 0xFFFFFF) as u32
    }
}

/// Decoded `InstLeaR` instruction.
#[derive(Clone, Copy)]
pub struct InstLeaR(u64);

impl InstLeaR {
    /// Creates a new decoder from a raw opcode word.
    #[inline(always)]
    #[must_use]
    pub const fn new(opcode: u64) -> Self {
        Self(opcode)
    }
    #[inline(always)]
    #[must_use]
    pub fn dest(self) -> u32 {
        (self.0 & 0xFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn src_a(self) -> u32 {
        ((self.0 >> 8) & 0xFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn src_b(self) -> u32 {
        ((self.0 >> 20) & 0xFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn pred(self) -> u32 {
        ((self.0 >> 16) & 0x7) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn pred_inv(self) -> bool {
        (self.0 & 0x80000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn write_cc(self) -> bool {
        (self.0 & 0x800000000000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn x(self) -> bool {
        (self.0 & 0x400000000000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn neg_a(self) -> bool {
        (self.0 & 0x200000000000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn imm_u5(self) -> u32 {
        ((self.0 >> 39) & 0x1F) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn dest_pred(self) -> u32 {
        ((self.0 >> 48) & 0x7) as u32
    }
}

/// Decoded `InstLeaI` instruction.
#[derive(Clone, Copy)]
pub struct InstLeaI(u64);

impl InstLeaI {
    /// Creates a new decoder from a raw opcode word.
    #[inline(always)]
    #[must_use]
    pub const fn new(opcode: u64) -> Self {
        Self(opcode)
    }
    #[inline(always)]
    #[must_use]
    pub fn dest(self) -> u32 {
        (self.0 & 0xFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn src_a(self) -> u32 {
        ((self.0 >> 8) & 0xFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn imm20(self) -> u32 {
        (((self.0 >> 37) & 0x80000) | ((self.0 >> 20) & 0x7FFFF)) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn pred(self) -> u32 {
        ((self.0 >> 16) & 0x7) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn pred_inv(self) -> bool {
        (self.0 & 0x80000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn write_cc(self) -> bool {
        (self.0 & 0x800000000000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn x(self) -> bool {
        (self.0 & 0x400000000000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn neg_a(self) -> bool {
        (self.0 & 0x200000000000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn imm_u5(self) -> u32 {
        ((self.0 >> 39) & 0x1F) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn dest_pred(self) -> u32 {
        ((self.0 >> 48) & 0x7) as u32
    }
}

/// Decoded `InstLeaC` instruction.
#[derive(Clone, Copy)]
pub struct InstLeaC(u64);

impl InstLeaC {
    /// Creates a new decoder from a raw opcode word.
    #[inline(always)]
    #[must_use]
    pub const fn new(opcode: u64) -> Self {
        Self(opcode)
    }
    #[inline(always)]
    #[must_use]
    pub fn dest(self) -> u32 {
        (self.0 & 0xFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn src_a(self) -> u32 {
        ((self.0 >> 8) & 0xFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn cbuf_slot(self) -> u32 {
        ((self.0 >> 34) & 0x1F) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn cbuf_offset(self) -> u32 {
        ((self.0 >> 20) & 0x3FFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn pred(self) -> u32 {
        ((self.0 >> 16) & 0x7) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn pred_inv(self) -> bool {
        (self.0 & 0x80000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn write_cc(self) -> bool {
        (self.0 & 0x800000000000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn x(self) -> bool {
        (self.0 & 0x400000000000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn neg_a(self) -> bool {
        (self.0 & 0x200000000000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn imm_u5(self) -> u32 {
        ((self.0 >> 39) & 0x1F) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn dest_pred(self) -> u32 {
        ((self.0 >> 48) & 0x7) as u32
    }
}

/// Decoded `InstLeaHiR` instruction.
#[derive(Clone, Copy)]
pub struct InstLeaHiR(u64);

impl InstLeaHiR {
    /// Creates a new decoder from a raw opcode word.
    #[inline(always)]
    #[must_use]
    pub const fn new(opcode: u64) -> Self {
        Self(opcode)
    }
    #[inline(always)]
    #[must_use]
    pub fn dest(self) -> u32 {
        (self.0 & 0xFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn src_a(self) -> u32 {
        ((self.0 >> 8) & 0xFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn src_b(self) -> u32 {
        ((self.0 >> 20) & 0xFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn src_c(self) -> u32 {
        ((self.0 >> 39) & 0xFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn pred(self) -> u32 {
        ((self.0 >> 16) & 0x7) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn pred_inv(self) -> bool {
        (self.0 & 0x80000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn write_cc(self) -> bool {
        (self.0 & 0x800000000000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn x(self) -> bool {
        (self.0 & 0x4000000000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn neg_a(self) -> bool {
        (self.0 & 0x2000000000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn imm_u5(self) -> u32 {
        ((self.0 >> 28) & 0x1F) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn dest_pred(self) -> u32 {
        ((self.0 >> 48) & 0x7) as u32
    }
}

/// Decoded `InstLeaHiC` instruction.
#[derive(Clone, Copy)]
pub struct InstLeaHiC(u64);

impl InstLeaHiC {
    /// Creates a new decoder from a raw opcode word.
    #[inline(always)]
    #[must_use]
    pub const fn new(opcode: u64) -> Self {
        Self(opcode)
    }
    #[inline(always)]
    #[must_use]
    pub fn dest(self) -> u32 {
        (self.0 & 0xFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn src_a(self) -> u32 {
        ((self.0 >> 8) & 0xFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn cbuf_slot(self) -> u32 {
        ((self.0 >> 34) & 0x1F) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn cbuf_offset(self) -> u32 {
        ((self.0 >> 20) & 0x3FFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn src_c(self) -> u32 {
        ((self.0 >> 39) & 0xFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn pred(self) -> u32 {
        ((self.0 >> 16) & 0x7) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn pred_inv(self) -> bool {
        (self.0 & 0x80000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn write_cc(self) -> bool {
        (self.0 & 0x800000000000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn x(self) -> bool {
        (self.0 & 0x200000000000000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn neg_a(self) -> bool {
        (self.0 & 0x100000000000000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn imm_u5(self) -> u32 {
        ((self.0 >> 51) & 0x1F) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn dest_pred(self) -> u32 {
        ((self.0 >> 48) & 0x7) as u32
    }
}

/// Decoded `InstLepc` instruction.
#[derive(Clone, Copy)]
#[allow(dead_code)]
pub struct InstLepc(u64);

impl InstLepc {
    /// Creates a new decoder from a raw opcode word.
    #[inline(always)]
    #[must_use]
    pub const fn new(opcode: u64) -> Self {
        Self(opcode)
    }
}

/// Decoded `InstLongjmp` instruction.
#[derive(Clone, Copy)]
pub struct InstLongjmp(u64);

impl InstLongjmp {
    /// Creates a new decoder from a raw opcode word.
    #[inline(always)]
    #[must_use]
    pub const fn new(opcode: u64) -> Self {
        Self(opcode)
    }
    #[inline(always)]
    #[must_use]
    pub fn ccc(self) -> super::operand_enums::Ccc {
        unsafe { core::mem::transmute((self.0 & 0x1F) as u8) }
    }
}

/// Decoded `InstLopR` instruction.
#[derive(Clone, Copy)]
pub struct InstLopR(u64);

impl InstLopR {
    /// Creates a new decoder from a raw opcode word.
    #[inline(always)]
    #[must_use]
    pub const fn new(opcode: u64) -> Self {
        Self(opcode)
    }
    #[inline(always)]
    #[must_use]
    pub fn dest(self) -> u32 {
        (self.0 & 0xFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn src_a(self) -> u32 {
        ((self.0 >> 8) & 0xFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn src_b(self) -> u32 {
        ((self.0 >> 20) & 0xFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn pred(self) -> u32 {
        ((self.0 >> 16) & 0x7) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn pred_inv(self) -> bool {
        (self.0 & 0x80000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn write_cc(self) -> bool {
        (self.0 & 0x800000000000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn dest_pred(self) -> u32 {
        ((self.0 >> 48) & 0x7) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn predicate_op(self) -> super::operand_enums::PredicateOp {
        unsafe { core::mem::transmute(((self.0 >> 44) & 0x3) as u8) }
    }
    #[inline(always)]
    #[must_use]
    pub fn x(self) -> bool {
        (self.0 & 0x80000000000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn lop(self) -> super::operand_enums::LogicOp {
        unsafe { core::mem::transmute(((self.0 >> 41) & 0x3) as u8) }
    }
    #[inline(always)]
    #[must_use]
    pub fn neg_a(self) -> bool {
        (self.0 & 0x8000000000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn neg_b(self) -> bool {
        (self.0 & 0x10000000000) != 0
    }
}

/// Decoded `InstLopI` instruction.
#[derive(Clone, Copy)]
pub struct InstLopI(u64);

impl InstLopI {
    /// Creates a new decoder from a raw opcode word.
    #[inline(always)]
    #[must_use]
    pub const fn new(opcode: u64) -> Self {
        Self(opcode)
    }
    #[inline(always)]
    #[must_use]
    pub fn dest(self) -> u32 {
        (self.0 & 0xFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn src_a(self) -> u32 {
        ((self.0 >> 8) & 0xFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn imm20(self) -> u32 {
        (((self.0 >> 37) & 0x80000) | ((self.0 >> 20) & 0x7FFFF)) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn pred(self) -> u32 {
        ((self.0 >> 16) & 0x7) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn pred_inv(self) -> bool {
        (self.0 & 0x80000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn write_cc(self) -> bool {
        (self.0 & 0x800000000000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn dest_pred(self) -> u32 {
        ((self.0 >> 48) & 0x7) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn predicate_op(self) -> super::operand_enums::PredicateOp {
        unsafe { core::mem::transmute(((self.0 >> 44) & 0x3) as u8) }
    }
    #[inline(always)]
    #[must_use]
    pub fn x(self) -> bool {
        (self.0 & 0x80000000000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn logic_op(self) -> super::operand_enums::LogicOp {
        unsafe { core::mem::transmute(((self.0 >> 41) & 0x3) as u8) }
    }
    #[inline(always)]
    #[must_use]
    pub fn neg_a(self) -> bool {
        (self.0 & 0x8000000000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn neg_b(self) -> bool {
        (self.0 & 0x10000000000) != 0
    }
}

/// Decoded `InstLopC` instruction.
#[derive(Clone, Copy)]
pub struct InstLopC(u64);

impl InstLopC {
    /// Creates a new decoder from a raw opcode word.
    #[inline(always)]
    #[must_use]
    pub const fn new(opcode: u64) -> Self {
        Self(opcode)
    }
    #[inline(always)]
    #[must_use]
    pub fn dest(self) -> u32 {
        (self.0 & 0xFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn src_a(self) -> u32 {
        ((self.0 >> 8) & 0xFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn cbuf_slot(self) -> u32 {
        ((self.0 >> 34) & 0x1F) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn cbuf_offset(self) -> u32 {
        ((self.0 >> 20) & 0x3FFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn pred(self) -> u32 {
        ((self.0 >> 16) & 0x7) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn pred_inv(self) -> bool {
        (self.0 & 0x80000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn write_cc(self) -> bool {
        (self.0 & 0x800000000000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn dest_pred(self) -> u32 {
        ((self.0 >> 48) & 0x7) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn predicate_op(self) -> super::operand_enums::PredicateOp {
        unsafe { core::mem::transmute(((self.0 >> 44) & 0x3) as u8) }
    }
    #[inline(always)]
    #[must_use]
    pub fn x(self) -> bool {
        (self.0 & 0x80000000000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn logic_op(self) -> super::operand_enums::LogicOp {
        unsafe { core::mem::transmute(((self.0 >> 41) & 0x3) as u8) }
    }
    #[inline(always)]
    #[must_use]
    pub fn neg_a(self) -> bool {
        (self.0 & 0x8000000000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn neg_b(self) -> bool {
        (self.0 & 0x10000000000) != 0
    }
}

/// Decoded `InstLop3R` instruction.
#[derive(Clone, Copy)]
pub struct InstLop3R(u64);

impl InstLop3R {
    /// Creates a new decoder from a raw opcode word.
    #[inline(always)]
    #[must_use]
    pub const fn new(opcode: u64) -> Self {
        Self(opcode)
    }
    #[inline(always)]
    #[must_use]
    pub fn dest(self) -> u32 {
        (self.0 & 0xFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn src_a(self) -> u32 {
        ((self.0 >> 8) & 0xFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn src_b(self) -> u32 {
        ((self.0 >> 20) & 0xFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn src_c(self) -> u32 {
        ((self.0 >> 39) & 0xFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn pred(self) -> u32 {
        ((self.0 >> 16) & 0x7) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn pred_inv(self) -> bool {
        (self.0 & 0x80000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn write_cc(self) -> bool {
        (self.0 & 0x800000000000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn dest_pred(self) -> u32 {
        ((self.0 >> 48) & 0x7) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn predicate_op(self) -> super::operand_enums::PredicateOp {
        unsafe { core::mem::transmute(((self.0 >> 36) & 0x3) as u8) }
    }
    #[inline(always)]
    #[must_use]
    pub fn x(self) -> bool {
        (self.0 & 0x4000000000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn imm(self) -> u32 {
        ((self.0 >> 28) & 0xFF) as u32
    }
}

/// Decoded `InstLop3I` instruction.
#[derive(Clone, Copy)]
pub struct InstLop3I(u64);

impl InstLop3I {
    /// Creates a new decoder from a raw opcode word.
    #[inline(always)]
    #[must_use]
    pub const fn new(opcode: u64) -> Self {
        Self(opcode)
    }
    #[inline(always)]
    #[must_use]
    pub fn dest(self) -> u32 {
        (self.0 & 0xFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn src_a(self) -> u32 {
        ((self.0 >> 8) & 0xFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn imm20(self) -> u32 {
        (((self.0 >> 37) & 0x80000) | ((self.0 >> 20) & 0x7FFFF)) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn src_c(self) -> u32 {
        ((self.0 >> 39) & 0xFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn pred(self) -> u32 {
        ((self.0 >> 16) & 0x7) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn pred_inv(self) -> bool {
        (self.0 & 0x80000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn write_cc(self) -> bool {
        (self.0 & 0x800000000000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn x(self) -> bool {
        (self.0 & 0x200000000000000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn imm(self) -> u32 {
        ((self.0 >> 48) & 0xFF) as u32
    }
}

/// Decoded `InstLop3C` instruction.
#[derive(Clone, Copy)]
pub struct InstLop3C(u64);

impl InstLop3C {
    /// Creates a new decoder from a raw opcode word.
    #[inline(always)]
    #[must_use]
    pub const fn new(opcode: u64) -> Self {
        Self(opcode)
    }
    #[inline(always)]
    #[must_use]
    pub fn dest(self) -> u32 {
        (self.0 & 0xFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn src_a(self) -> u32 {
        ((self.0 >> 8) & 0xFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn cbuf_slot(self) -> u32 {
        ((self.0 >> 34) & 0x1F) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn cbuf_offset(self) -> u32 {
        ((self.0 >> 20) & 0x3FFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn src_c(self) -> u32 {
        ((self.0 >> 39) & 0xFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn pred(self) -> u32 {
        ((self.0 >> 16) & 0x7) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn pred_inv(self) -> bool {
        (self.0 & 0x80000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn write_cc(self) -> bool {
        (self.0 & 0x800000000000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn x(self) -> bool {
        (self.0 & 0x100000000000000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn imm(self) -> u32 {
        ((self.0 >> 48) & 0xFF) as u32
    }
}

/// Decoded `InstLop32i` instruction.
#[derive(Clone, Copy)]
pub struct InstLop32i(u64);

impl InstLop32i {
    /// Creates a new decoder from a raw opcode word.
    #[inline(always)]
    #[must_use]
    pub const fn new(opcode: u64) -> Self {
        Self(opcode)
    }
    #[inline(always)]
    #[must_use]
    pub fn dest(self) -> u32 {
        (self.0 & 0xFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn src_a(self) -> u32 {
        ((self.0 >> 8) & 0xFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn pred(self) -> u32 {
        ((self.0 >> 16) & 0x7) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn pred_inv(self) -> bool {
        (self.0 & 0x80000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn write_cc(self) -> bool {
        (self.0 & 0x10000000000000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn imm32(self) -> u32 {
        (self.0 >> 20) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn x(self) -> bool {
        (self.0 & 0x200000000000000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn logic_op(self) -> super::operand_enums::LogicOp {
        unsafe { core::mem::transmute(((self.0 >> 53) & 0x3) as u8) }
    }
    #[inline(always)]
    #[must_use]
    pub fn neg_a(self) -> bool {
        (self.0 & 0x80000000000000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn neg_b(self) -> bool {
        (self.0 & 0x100000000000000) != 0
    }
}

/// Decoded `InstMembar` instruction.
#[derive(Clone, Copy)]
pub struct InstMembar(u64);

impl InstMembar {
    /// Creates a new decoder from a raw opcode word.
    #[inline(always)]
    #[must_use]
    pub const fn new(opcode: u64) -> Self {
        Self(opcode)
    }
    #[inline(always)]
    #[must_use]
    pub fn pred(self) -> u32 {
        ((self.0 >> 16) & 0x7) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn pred_inv(self) -> bool {
        (self.0 & 0x80000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn membar(self) -> super::operand_enums::MembarScope {
        unsafe { core::mem::transmute(((self.0 >> 8) & 0x3) as u8) }
    }
    #[inline(always)]
    #[must_use]
    pub fn ivall(self) -> super::operand_enums::Ivall {
        super::operand_enums::Ivall::from((self.0 & 0x3) as u8)
    }
}

/// Decoded `InstMovR` instruction.
#[derive(Clone, Copy)]
pub struct InstMovR(u64);

impl InstMovR {
    /// Creates a new decoder from a raw opcode word.
    #[inline(always)]
    #[must_use]
    pub const fn new(opcode: u64) -> Self {
        Self(opcode)
    }
    #[inline(always)]
    #[must_use]
    pub fn dest(self) -> u32 {
        (self.0 & 0xFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn src_a(self) -> u32 {
        ((self.0 >> 20) & 0xFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn pred(self) -> u32 {
        ((self.0 >> 16) & 0x7) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn pred_inv(self) -> bool {
        (self.0 & 0x80000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn quad_mask(self) -> u32 {
        ((self.0 >> 39) & 0xF) as u32
    }
}

/// Decoded `InstMovI` instruction.
#[derive(Clone, Copy)]
pub struct InstMovI(u64);

impl InstMovI {
    /// Creates a new decoder from a raw opcode word.
    #[inline(always)]
    #[must_use]
    pub const fn new(opcode: u64) -> Self {
        Self(opcode)
    }
    #[inline(always)]
    #[must_use]
    pub fn dest(self) -> u32 {
        (self.0 & 0xFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn imm20(self) -> u32 {
        (((self.0 >> 37) & 0x80000) | ((self.0 >> 20) & 0x7FFFF)) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn pred(self) -> u32 {
        ((self.0 >> 16) & 0x7) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn pred_inv(self) -> bool {
        (self.0 & 0x80000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn quad_mask(self) -> u32 {
        ((self.0 >> 39) & 0xF) as u32
    }
}

/// Decoded `InstMovC` instruction.
#[derive(Clone, Copy)]
pub struct InstMovC(u64);

impl InstMovC {
    /// Creates a new decoder from a raw opcode word.
    #[inline(always)]
    #[must_use]
    pub const fn new(opcode: u64) -> Self {
        Self(opcode)
    }
    #[inline(always)]
    #[must_use]
    pub fn dest(self) -> u32 {
        (self.0 & 0xFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn cbuf_slot(self) -> u32 {
        ((self.0 >> 34) & 0x1F) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn cbuf_offset(self) -> u32 {
        ((self.0 >> 20) & 0x3FFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn pred(self) -> u32 {
        ((self.0 >> 16) & 0x7) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn pred_inv(self) -> bool {
        (self.0 & 0x80000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn quad_mask(self) -> u32 {
        ((self.0 >> 39) & 0xF) as u32
    }
}

/// Decoded `InstMov32i` instruction.
#[derive(Clone, Copy)]
pub struct InstMov32i(u64);

impl InstMov32i {
    /// Creates a new decoder from a raw opcode word.
    #[inline(always)]
    #[must_use]
    pub const fn new(opcode: u64) -> Self {
        Self(opcode)
    }
    #[inline(always)]
    #[must_use]
    pub fn dest(self) -> u32 {
        (self.0 & 0xFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn imm32(self) -> u32 {
        (self.0 >> 20) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn pred(self) -> u32 {
        ((self.0 >> 16) & 0x7) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn pred_inv(self) -> bool {
        (self.0 & 0x80000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn quad_mask(self) -> u32 {
        ((self.0 >> 12) & 0xF) as u32
    }
}

/// Decoded `InstMufu` instruction.
#[derive(Clone, Copy)]
pub struct InstMufu(u64);

impl InstMufu {
    /// Creates a new decoder from a raw opcode word.
    #[inline(always)]
    #[must_use]
    pub const fn new(opcode: u64) -> Self {
        Self(opcode)
    }
    #[inline(always)]
    #[must_use]
    pub fn dest(self) -> u32 {
        (self.0 & 0xFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn src_a(self) -> u32 {
        ((self.0 >> 8) & 0xFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn pred(self) -> u32 {
        ((self.0 >> 16) & 0x7) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn pred_inv(self) -> bool {
        (self.0 & 0x80000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn mufu_op(self) -> super::operand_enums::MufuOp {
        super::operand_enums::MufuOp::from(((self.0 >> 20) & 0xF) as u8)
    }
    #[inline(always)]
    #[must_use]
    pub fn abs_a(self) -> bool {
        (self.0 & 0x400000000000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn neg_a(self) -> bool {
        (self.0 & 0x1000000000000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn sat(self) -> bool {
        (self.0 & 0x4000000000000) != 0
    }
}

/// Decoded `InstNop` instruction.
#[derive(Clone, Copy)]
pub struct InstNop(u64);

impl InstNop {
    /// Creates a new decoder from a raw opcode word.
    #[inline(always)]
    #[must_use]
    pub const fn new(opcode: u64) -> Self {
        Self(opcode)
    }
    #[inline(always)]
    #[must_use]
    pub fn pred(self) -> u32 {
        ((self.0 >> 16) & 0x7) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn pred_inv(self) -> bool {
        (self.0 & 0x80000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn imm16(self) -> u32 {
        ((self.0 >> 20) & 0xFFFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn trig(self) -> bool {
        (self.0 & 0x2000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn ccc(self) -> super::operand_enums::Ccc {
        unsafe { core::mem::transmute(((self.0 >> 8) & 0x1F) as u8) }
    }
}

/// Decoded `InstOutR` instruction.
#[derive(Clone, Copy)]
pub struct InstOutR(u64);

impl InstOutR {
    /// Creates a new decoder from a raw opcode word.
    #[inline(always)]
    #[must_use]
    pub const fn new(opcode: u64) -> Self {
        Self(opcode)
    }
    #[inline(always)]
    #[must_use]
    pub fn dest(self) -> u32 {
        (self.0 & 0xFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn src_a(self) -> u32 {
        ((self.0 >> 8) & 0xFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn src_b(self) -> u32 {
        ((self.0 >> 20) & 0xFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn pred(self) -> u32 {
        ((self.0 >> 16) & 0x7) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn pred_inv(self) -> bool {
        (self.0 & 0x80000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn out_type(self) -> super::operand_enums::OutType {
        super::operand_enums::OutType::from(((self.0 >> 39) & 0x3) as u8)
    }
}

/// Decoded `InstOutI` instruction.
#[derive(Clone, Copy)]
pub struct InstOutI(u64);

impl InstOutI {
    /// Creates a new decoder from a raw opcode word.
    #[inline(always)]
    #[must_use]
    pub const fn new(opcode: u64) -> Self {
        Self(opcode)
    }
    #[inline(always)]
    #[must_use]
    pub fn dest(self) -> u32 {
        (self.0 & 0xFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn src_a(self) -> u32 {
        ((self.0 >> 8) & 0xFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn imm20(self) -> u32 {
        (((self.0 >> 37) & 0x80000) | ((self.0 >> 20) & 0x7FFFF)) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn pred(self) -> u32 {
        ((self.0 >> 16) & 0x7) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn pred_inv(self) -> bool {
        (self.0 & 0x80000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn out_type(self) -> super::operand_enums::OutType {
        super::operand_enums::OutType::from(((self.0 >> 39) & 0x3) as u8)
    }
}

/// Decoded `InstOutC` instruction.
#[derive(Clone, Copy)]
pub struct InstOutC(u64);

impl InstOutC {
    /// Creates a new decoder from a raw opcode word.
    #[inline(always)]
    #[must_use]
    pub const fn new(opcode: u64) -> Self {
        Self(opcode)
    }
    #[inline(always)]
    #[must_use]
    pub fn dest(self) -> u32 {
        (self.0 & 0xFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn src_a(self) -> u32 {
        ((self.0 >> 8) & 0xFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn cbuf_slot(self) -> u32 {
        ((self.0 >> 34) & 0x1F) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn cbuf_offset(self) -> u32 {
        ((self.0 >> 20) & 0x3FFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn pred(self) -> u32 {
        ((self.0 >> 16) & 0x7) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn pred_inv(self) -> bool {
        (self.0 & 0x80000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn out_type(self) -> super::operand_enums::OutType {
        super::operand_enums::OutType::from(((self.0 >> 39) & 0x3) as u8)
    }
}

/// Decoded `InstP2rR` instruction.
#[derive(Clone, Copy)]
pub struct InstP2rR(u64);

impl InstP2rR {
    /// Creates a new decoder from a raw opcode word.
    #[inline(always)]
    #[must_use]
    pub const fn new(opcode: u64) -> Self {
        Self(opcode)
    }
    #[inline(always)]
    #[must_use]
    pub fn dest(self) -> u32 {
        (self.0 & 0xFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn src_a(self) -> u32 {
        ((self.0 >> 8) & 0xFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn src_b(self) -> u32 {
        ((self.0 >> 20) & 0xFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn pred(self) -> u32 {
        ((self.0 >> 16) & 0x7) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn pred_inv(self) -> bool {
        (self.0 & 0x80000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn byte_sel(self) -> super::operand_enums::ByteSel {
        unsafe { core::mem::transmute(((self.0 >> 41) & 0x3) as u8) }
    }
    #[inline(always)]
    #[must_use]
    pub fn ccpr(self) -> bool {
        (self.0 & 0x10000000000) != 0
    }
}

/// Decoded `InstP2rI` instruction.
#[derive(Clone, Copy)]
pub struct InstP2rI(u64);

impl InstP2rI {
    /// Creates a new decoder from a raw opcode word.
    #[inline(always)]
    #[must_use]
    pub const fn new(opcode: u64) -> Self {
        Self(opcode)
    }
    #[inline(always)]
    #[must_use]
    pub fn dest(self) -> u32 {
        (self.0 & 0xFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn src_a(self) -> u32 {
        ((self.0 >> 8) & 0xFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn imm20(self) -> u32 {
        (((self.0 >> 37) & 0x80000) | ((self.0 >> 20) & 0x7FFFF)) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn pred(self) -> u32 {
        ((self.0 >> 16) & 0x7) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn pred_inv(self) -> bool {
        (self.0 & 0x80000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn byte_sel(self) -> super::operand_enums::ByteSel {
        unsafe { core::mem::transmute(((self.0 >> 41) & 0x3) as u8) }
    }
    #[inline(always)]
    #[must_use]
    pub fn ccpr(self) -> bool {
        (self.0 & 0x10000000000) != 0
    }
}

/// Decoded `InstP2rC` instruction.
#[derive(Clone, Copy)]
pub struct InstP2rC(u64);

impl InstP2rC {
    /// Creates a new decoder from a raw opcode word.
    #[inline(always)]
    #[must_use]
    pub const fn new(opcode: u64) -> Self {
        Self(opcode)
    }
    #[inline(always)]
    #[must_use]
    pub fn dest(self) -> u32 {
        (self.0 & 0xFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn src_a(self) -> u32 {
        ((self.0 >> 8) & 0xFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn cbuf_slot(self) -> u32 {
        ((self.0 >> 34) & 0x1F) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn cbuf_offset(self) -> u32 {
        ((self.0 >> 20) & 0x3FFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn pred(self) -> u32 {
        ((self.0 >> 16) & 0x7) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn pred_inv(self) -> bool {
        (self.0 & 0x80000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn byte_sel(self) -> super::operand_enums::ByteSel {
        unsafe { core::mem::transmute(((self.0 >> 41) & 0x3) as u8) }
    }
    #[inline(always)]
    #[must_use]
    pub fn ccpr(self) -> bool {
        (self.0 & 0x10000000000) != 0
    }
}

/// Decoded `InstPbk` instruction.
#[derive(Clone, Copy)]
pub struct InstPbk(u64);

impl InstPbk {
    /// Creates a new decoder from a raw opcode word.
    #[inline(always)]
    #[must_use]
    pub const fn new(opcode: u64) -> Self {
        Self(opcode)
    }
    #[inline(always)]
    #[must_use]
    pub fn imm24(self) -> u32 {
        ((self.0 >> 20) & 0xFFFFFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn ca(self) -> bool {
        (self.0 & 0x20) != 0
    }
}

/// Decoded `InstPcnt` instruction.
#[derive(Clone, Copy)]
pub struct InstPcnt(u64);

impl InstPcnt {
    /// Creates a new decoder from a raw opcode word.
    #[inline(always)]
    #[must_use]
    pub const fn new(opcode: u64) -> Self {
        Self(opcode)
    }
    #[inline(always)]
    #[must_use]
    pub fn imm24(self) -> u32 {
        ((self.0 >> 20) & 0xFFFFFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn ca(self) -> bool {
        (self.0 & 0x20) != 0
    }
}

/// Decoded `InstPexit` instruction.
#[derive(Clone, Copy)]
pub struct InstPexit(u64);

impl InstPexit {
    /// Creates a new decoder from a raw opcode word.
    #[inline(always)]
    #[must_use]
    pub const fn new(opcode: u64) -> Self {
        Self(opcode)
    }
    #[inline(always)]
    #[must_use]
    pub fn imm24(self) -> u32 {
        ((self.0 >> 20) & 0xFFFFFF) as u32
    }
}

/// Decoded `InstPixld` instruction.
#[derive(Clone, Copy)]
pub struct InstPixld(u64);

impl InstPixld {
    /// Creates a new decoder from a raw opcode word.
    #[inline(always)]
    #[must_use]
    pub const fn new(opcode: u64) -> Self {
        Self(opcode)
    }
    #[inline(always)]
    #[must_use]
    pub fn dest(self) -> u32 {
        (self.0 & 0xFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn src_a(self) -> u32 {
        ((self.0 >> 8) & 0xFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn pred(self) -> u32 {
        ((self.0 >> 16) & 0x7) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn pred_inv(self) -> bool {
        (self.0 & 0x80000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn dest_pred(self) -> u32 {
        ((self.0 >> 45) & 0x7) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn pix_mode(self) -> super::operand_enums::PixMode {
        super::operand_enums::PixMode::from(((self.0 >> 31) & 0x7) as u8)
    }
    #[inline(always)]
    #[must_use]
    pub fn imm8(self) -> u32 {
        ((self.0 >> 20) & 0xFF) as u32
    }
}

/// Decoded `InstPlongjmp` instruction.
#[derive(Clone, Copy)]
pub struct InstPlongjmp(u64);

impl InstPlongjmp {
    /// Creates a new decoder from a raw opcode word.
    #[inline(always)]
    #[must_use]
    pub const fn new(opcode: u64) -> Self {
        Self(opcode)
    }
    #[inline(always)]
    #[must_use]
    pub fn imm24(self) -> u32 {
        ((self.0 >> 20) & 0xFFFFFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn ca(self) -> bool {
        (self.0 & 0x20) != 0
    }
}

/// Decoded `InstPopcR` instruction.
#[derive(Clone, Copy)]
pub struct InstPopcR(u64);

impl InstPopcR {
    /// Creates a new decoder from a raw opcode word.
    #[inline(always)]
    #[must_use]
    pub const fn new(opcode: u64) -> Self {
        Self(opcode)
    }
    #[inline(always)]
    #[must_use]
    pub fn dest(self) -> u32 {
        (self.0 & 0xFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn src_b(self) -> u32 {
        ((self.0 >> 20) & 0xFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn pred(self) -> u32 {
        ((self.0 >> 16) & 0x7) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn pred_inv(self) -> bool {
        (self.0 & 0x80000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn neg_b(self) -> bool {
        (self.0 & 0x10000000000) != 0
    }
}

/// Decoded `InstPopcI` instruction.
#[derive(Clone, Copy)]
pub struct InstPopcI(u64);

impl InstPopcI {
    /// Creates a new decoder from a raw opcode word.
    #[inline(always)]
    #[must_use]
    pub const fn new(opcode: u64) -> Self {
        Self(opcode)
    }
    #[inline(always)]
    #[must_use]
    pub fn dest(self) -> u32 {
        (self.0 & 0xFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn imm20(self) -> u32 {
        (((self.0 >> 37) & 0x80000) | ((self.0 >> 20) & 0x7FFFF)) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn pred(self) -> u32 {
        ((self.0 >> 16) & 0x7) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn pred_inv(self) -> bool {
        (self.0 & 0x80000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn neg_b(self) -> bool {
        (self.0 & 0x10000000000) != 0
    }
}

/// Decoded `InstPopcC` instruction.
#[derive(Clone, Copy)]
pub struct InstPopcC(u64);

impl InstPopcC {
    /// Creates a new decoder from a raw opcode word.
    #[inline(always)]
    #[must_use]
    pub const fn new(opcode: u64) -> Self {
        Self(opcode)
    }
    #[inline(always)]
    #[must_use]
    pub fn dest(self) -> u32 {
        (self.0 & 0xFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn cbuf_slot(self) -> u32 {
        ((self.0 >> 34) & 0x1F) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn cbuf_offset(self) -> u32 {
        ((self.0 >> 20) & 0x3FFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn pred(self) -> u32 {
        ((self.0 >> 16) & 0x7) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn pred_inv(self) -> bool {
        (self.0 & 0x80000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn neg_b(self) -> bool {
        (self.0 & 0x10000000000) != 0
    }
}

/// Decoded `InstPret` instruction.
#[derive(Clone, Copy)]
pub struct InstPret(u64);

impl InstPret {
    /// Creates a new decoder from a raw opcode word.
    #[inline(always)]
    #[must_use]
    pub const fn new(opcode: u64) -> Self {
        Self(opcode)
    }
    #[inline(always)]
    #[must_use]
    pub fn ca(self) -> bool {
        (self.0 & 0x20) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn imm24(self) -> u32 {
        ((self.0 >> 20) & 0xFFFFFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn inc(self) -> bool {
        (self.0 & 0x40) != 0
    }
}

/// Decoded `InstPrmtR` instruction.
#[derive(Clone, Copy)]
pub struct InstPrmtR(u64);

impl InstPrmtR {
    /// Creates a new decoder from a raw opcode word.
    #[inline(always)]
    #[must_use]
    pub const fn new(opcode: u64) -> Self {
        Self(opcode)
    }
    #[inline(always)]
    #[must_use]
    pub fn dest(self) -> u32 {
        (self.0 & 0xFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn src_a(self) -> u32 {
        ((self.0 >> 8) & 0xFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn src_b(self) -> u32 {
        ((self.0 >> 20) & 0xFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn src_c(self) -> u32 {
        ((self.0 >> 39) & 0xFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn pred(self) -> u32 {
        ((self.0 >> 16) & 0x7) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn pred_inv(self) -> bool {
        (self.0 & 0x80000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn p_mode(self) -> super::operand_enums::PMode {
        super::operand_enums::PMode::from(((self.0 >> 48) & 0xF) as u8)
    }
}

/// Decoded `InstPrmtI` instruction.
#[derive(Clone, Copy)]
pub struct InstPrmtI(u64);

impl InstPrmtI {
    /// Creates a new decoder from a raw opcode word.
    #[inline(always)]
    #[must_use]
    pub const fn new(opcode: u64) -> Self {
        Self(opcode)
    }
    #[inline(always)]
    #[must_use]
    pub fn dest(self) -> u32 {
        (self.0 & 0xFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn src_a(self) -> u32 {
        ((self.0 >> 8) & 0xFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn imm20(self) -> u32 {
        (((self.0 >> 37) & 0x80000) | ((self.0 >> 20) & 0x7FFFF)) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn src_c(self) -> u32 {
        ((self.0 >> 39) & 0xFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn pred(self) -> u32 {
        ((self.0 >> 16) & 0x7) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn pred_inv(self) -> bool {
        (self.0 & 0x80000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn p_mode(self) -> super::operand_enums::PMode {
        super::operand_enums::PMode::from(((self.0 >> 48) & 0xF) as u8)
    }
}

/// Decoded `InstPrmtC` instruction.
#[derive(Clone, Copy)]
pub struct InstPrmtC(u64);

impl InstPrmtC {
    /// Creates a new decoder from a raw opcode word.
    #[inline(always)]
    #[must_use]
    pub const fn new(opcode: u64) -> Self {
        Self(opcode)
    }
    #[inline(always)]
    #[must_use]
    pub fn dest(self) -> u32 {
        (self.0 & 0xFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn src_a(self) -> u32 {
        ((self.0 >> 8) & 0xFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn cbuf_slot(self) -> u32 {
        ((self.0 >> 34) & 0x1F) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn cbuf_offset(self) -> u32 {
        ((self.0 >> 20) & 0x3FFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn src_c(self) -> u32 {
        ((self.0 >> 39) & 0xFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn pred(self) -> u32 {
        ((self.0 >> 16) & 0x7) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn pred_inv(self) -> bool {
        (self.0 & 0x80000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn p_mode(self) -> super::operand_enums::PMode {
        super::operand_enums::PMode::from(((self.0 >> 48) & 0xF) as u8)
    }
}

/// Decoded `InstPrmtRc` instruction.
#[derive(Clone, Copy)]
pub struct InstPrmtRc(u64);

impl InstPrmtRc {
    /// Creates a new decoder from a raw opcode word.
    #[inline(always)]
    #[must_use]
    pub const fn new(opcode: u64) -> Self {
        Self(opcode)
    }
    #[inline(always)]
    #[must_use]
    pub fn dest(self) -> u32 {
        (self.0 & 0xFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn src_a(self) -> u32 {
        ((self.0 >> 8) & 0xFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn src_c(self) -> u32 {
        ((self.0 >> 39) & 0xFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn cbuf_slot(self) -> u32 {
        ((self.0 >> 34) & 0x1F) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn cbuf_offset(self) -> u32 {
        ((self.0 >> 20) & 0x3FFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn pred(self) -> u32 {
        ((self.0 >> 16) & 0x7) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn pred_inv(self) -> bool {
        (self.0 & 0x80000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn p_mode(self) -> super::operand_enums::PMode {
        super::operand_enums::PMode::from(((self.0 >> 48) & 0xF) as u8)
    }
}

/// Decoded `InstPset` instruction.
#[derive(Clone, Copy)]
pub struct InstPset(u64);

impl InstPset {
    /// Creates a new decoder from a raw opcode word.
    #[inline(always)]
    #[must_use]
    pub const fn new(opcode: u64) -> Self {
        Self(opcode)
    }
    #[inline(always)]
    #[must_use]
    pub fn dest(self) -> u32 {
        (self.0 & 0xFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn pred(self) -> u32 {
        ((self.0 >> 16) & 0x7) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn pred_inv(self) -> bool {
        (self.0 & 0x80000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn write_cc(self) -> bool {
        (self.0 & 0x800000000000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn src2_pred(self) -> u32 {
        ((self.0 >> 12) & 0x7) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn src2_pred_inv(self) -> bool {
        (self.0 & 0x8000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn src1_pred(self) -> u32 {
        ((self.0 >> 29) & 0x7) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn src1_pred_inv(self) -> bool {
        (self.0 & 0x100000000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn src_pred(self) -> u32 {
        ((self.0 >> 39) & 0x7) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn src_pred_inv(self) -> bool {
        (self.0 & 0x40000000000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn bool_op_ab(self) -> super::operand_enums::BoolOp {
        super::operand_enums::BoolOp::from(((self.0 >> 24) & 0x3) as u8)
    }
    #[inline(always)]
    #[must_use]
    pub fn bool_op_c(self) -> super::operand_enums::BoolOp {
        super::operand_enums::BoolOp::from(((self.0 >> 45) & 0x3) as u8)
    }
    #[inline(always)]
    #[must_use]
    pub fn b_val(self) -> bool {
        (self.0 & 0x100000000000) != 0
    }
}

/// Decoded `InstPsetp` instruction.
#[derive(Clone, Copy)]
pub struct InstPsetp(u64);

impl InstPsetp {
    /// Creates a new decoder from a raw opcode word.
    #[inline(always)]
    #[must_use]
    pub const fn new(opcode: u64) -> Self {
        Self(opcode)
    }
    #[inline(always)]
    #[must_use]
    pub fn dest_pred(self) -> u32 {
        ((self.0 >> 3) & 0x7) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn pred(self) -> u32 {
        ((self.0 >> 16) & 0x7) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn pred_inv(self) -> bool {
        (self.0 & 0x80000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn dest_pred_inv(self) -> u32 {
        (self.0 & 0x7) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn src2_pred(self) -> u32 {
        ((self.0 >> 12) & 0x7) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn src2_pred_inv(self) -> bool {
        (self.0 & 0x8000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn src1_pred(self) -> u32 {
        ((self.0 >> 29) & 0x7) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn src1_pred_inv(self) -> bool {
        (self.0 & 0x100000000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn src_pred(self) -> u32 {
        ((self.0 >> 39) & 0x7) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn src_pred_inv(self) -> bool {
        (self.0 & 0x40000000000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn bool_op_ab(self) -> super::operand_enums::BoolOp {
        super::operand_enums::BoolOp::from(((self.0 >> 24) & 0x3) as u8)
    }
    #[inline(always)]
    #[must_use]
    pub fn bool_op_c(self) -> super::operand_enums::BoolOp {
        super::operand_enums::BoolOp::from(((self.0 >> 45) & 0x3) as u8)
    }
}

/// Decoded `InstR2b` instruction.
#[derive(Clone, Copy)]
pub struct InstR2b(u64);

impl InstR2b {
    /// Creates a new decoder from a raw opcode word.
    #[inline(always)]
    #[must_use]
    pub const fn new(opcode: u64) -> Self {
        Self(opcode)
    }
    #[inline(always)]
    #[must_use]
    pub fn src_b(self) -> u32 {
        ((self.0 >> 20) & 0xFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn pred(self) -> u32 {
        ((self.0 >> 16) & 0x7) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn pred_inv(self) -> bool {
        (self.0 & 0x80000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn mode(self) -> super::operand_enums::BarMode {
        super::operand_enums::BarMode::from(((self.0 >> 32) & 0x3) as u8)
    }
    #[inline(always)]
    #[must_use]
    pub fn name(self) -> u32 {
        ((self.0 >> 28) & 0xF) as u32
    }
}

/// Decoded `InstR2pR` instruction.
#[derive(Clone, Copy)]
pub struct InstR2pR(u64);

impl InstR2pR {
    /// Creates a new decoder from a raw opcode word.
    #[inline(always)]
    #[must_use]
    pub const fn new(opcode: u64) -> Self {
        Self(opcode)
    }
    #[inline(always)]
    #[must_use]
    pub fn src_a(self) -> u32 {
        ((self.0 >> 8) & 0xFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn src_b(self) -> u32 {
        ((self.0 >> 20) & 0xFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn pred(self) -> u32 {
        ((self.0 >> 16) & 0x7) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn pred_inv(self) -> bool {
        (self.0 & 0x80000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn byte_sel(self) -> super::operand_enums::ByteSel {
        unsafe { core::mem::transmute(((self.0 >> 41) & 0x3) as u8) }
    }
    #[inline(always)]
    #[must_use]
    pub fn ccpr(self) -> bool {
        (self.0 & 0x10000000000) != 0
    }
}

/// Decoded `InstR2pI` instruction.
#[derive(Clone, Copy)]
pub struct InstR2pI(u64);

impl InstR2pI {
    /// Creates a new decoder from a raw opcode word.
    #[inline(always)]
    #[must_use]
    pub const fn new(opcode: u64) -> Self {
        Self(opcode)
    }
    #[inline(always)]
    #[must_use]
    pub fn src_a(self) -> u32 {
        ((self.0 >> 8) & 0xFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn imm20(self) -> u32 {
        (((self.0 >> 37) & 0x80000) | ((self.0 >> 20) & 0x7FFFF)) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn pred(self) -> u32 {
        ((self.0 >> 16) & 0x7) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn pred_inv(self) -> bool {
        (self.0 & 0x80000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn byte_sel(self) -> super::operand_enums::ByteSel {
        unsafe { core::mem::transmute(((self.0 >> 41) & 0x3) as u8) }
    }
    #[inline(always)]
    #[must_use]
    pub fn ccpr(self) -> bool {
        (self.0 & 0x10000000000) != 0
    }
}

/// Decoded `InstR2pC` instruction.
#[derive(Clone, Copy)]
pub struct InstR2pC(u64);

impl InstR2pC {
    /// Creates a new decoder from a raw opcode word.
    #[inline(always)]
    #[must_use]
    pub const fn new(opcode: u64) -> Self {
        Self(opcode)
    }
    #[inline(always)]
    #[must_use]
    pub fn src_a(self) -> u32 {
        ((self.0 >> 8) & 0xFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn cbuf_slot(self) -> u32 {
        ((self.0 >> 34) & 0x1F) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn cbuf_offset(self) -> u32 {
        ((self.0 >> 20) & 0x3FFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn pred(self) -> u32 {
        ((self.0 >> 16) & 0x7) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn pred_inv(self) -> bool {
        (self.0 & 0x80000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn byte_sel(self) -> super::operand_enums::ByteSel {
        unsafe { core::mem::transmute(((self.0 >> 41) & 0x3) as u8) }
    }
    #[inline(always)]
    #[must_use]
    pub fn ccpr(self) -> bool {
        (self.0 & 0x10000000000) != 0
    }
}

/// Decoded `InstRam` instruction.
#[derive(Clone, Copy)]
#[allow(dead_code)]
pub struct InstRam(u64);

impl InstRam {
    /// Creates a new decoder from a raw opcode word.
    #[inline(always)]
    #[must_use]
    pub const fn new(opcode: u64) -> Self {
        Self(opcode)
    }
}

/// Decoded `InstRed` instruction.
#[derive(Clone, Copy)]
pub struct InstRed(u64);

impl InstRed {
    /// Creates a new decoder from a raw opcode word.
    #[inline(always)]
    #[must_use]
    pub const fn new(opcode: u64) -> Self {
        Self(opcode)
    }
    #[inline(always)]
    #[must_use]
    pub fn src_a(self) -> u32 {
        ((self.0 >> 8) & 0xFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn src_b(self) -> u32 {
        (self.0 & 0xFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn pred(self) -> u32 {
        ((self.0 >> 16) & 0x7) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn pred_inv(self) -> bool {
        (self.0 & 0x80000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn imm20(self) -> u32 {
        ((self.0 >> 28) & 0xFFFFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn red_size(self) -> super::operand_enums::AtomSize {
        super::operand_enums::AtomSize::from(((self.0 >> 20) & 0x7) as u8)
    }
    #[inline(always)]
    #[must_use]
    pub fn red_op(self) -> super::operand_enums::RedOp {
        unsafe { core::mem::transmute(((self.0 >> 23) & 0x7) as u8) }
    }
    #[inline(always)]
    #[must_use]
    pub fn e(self) -> bool {
        (self.0 & 0x1000000000000) != 0
    }
}

/// Decoded `InstRet` instruction.
#[derive(Clone, Copy)]
pub struct InstRet(u64);

impl InstRet {
    /// Creates a new decoder from a raw opcode word.
    #[inline(always)]
    #[must_use]
    pub const fn new(opcode: u64) -> Self {
        Self(opcode)
    }
    #[inline(always)]
    #[must_use]
    pub fn pred(self) -> u32 {
        ((self.0 >> 16) & 0x7) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn pred_inv(self) -> bool {
        (self.0 & 0x80000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn ccc(self) -> super::operand_enums::Ccc {
        unsafe { core::mem::transmute((self.0 & 0x1F) as u8) }
    }
}

/// Decoded `InstRroR` instruction.
#[derive(Clone, Copy)]
pub struct InstRroR(u64);

impl InstRroR {
    /// Creates a new decoder from a raw opcode word.
    #[inline(always)]
    #[must_use]
    pub const fn new(opcode: u64) -> Self {
        Self(opcode)
    }
    #[inline(always)]
    #[must_use]
    pub fn dest(self) -> u32 {
        (self.0 & 0xFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn src_b(self) -> u32 {
        ((self.0 >> 20) & 0xFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn pred(self) -> u32 {
        ((self.0 >> 16) & 0x7) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn pred_inv(self) -> bool {
        (self.0 & 0x80000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn abs_b(self) -> bool {
        (self.0 & 0x2000000000000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn neg_b(self) -> bool {
        (self.0 & 0x200000000000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn rro_op(self) -> bool {
        (self.0 & 0x8000000000) != 0
    }
}

/// Decoded `InstRroI` instruction.
#[derive(Clone, Copy)]
pub struct InstRroI(u64);

impl InstRroI {
    /// Creates a new decoder from a raw opcode word.
    #[inline(always)]
    #[must_use]
    pub const fn new(opcode: u64) -> Self {
        Self(opcode)
    }
    #[inline(always)]
    #[must_use]
    pub fn dest(self) -> u32 {
        (self.0 & 0xFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn imm20(self) -> u32 {
        (((self.0 >> 37) & 0x80000) | ((self.0 >> 20) & 0x7FFFF)) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn pred(self) -> u32 {
        ((self.0 >> 16) & 0x7) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn pred_inv(self) -> bool {
        (self.0 & 0x80000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn abs_b(self) -> bool {
        (self.0 & 0x2000000000000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn neg_b(self) -> bool {
        (self.0 & 0x200000000000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn rro_op(self) -> bool {
        (self.0 & 0x8000000000) != 0
    }
}

/// Decoded `InstRroC` instruction.
#[derive(Clone, Copy)]
pub struct InstRroC(u64);

impl InstRroC {
    /// Creates a new decoder from a raw opcode word.
    #[inline(always)]
    #[must_use]
    pub const fn new(opcode: u64) -> Self {
        Self(opcode)
    }
    #[inline(always)]
    #[must_use]
    pub fn dest(self) -> u32 {
        (self.0 & 0xFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn cbuf_slot(self) -> u32 {
        ((self.0 >> 34) & 0x1F) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn cbuf_offset(self) -> u32 {
        ((self.0 >> 20) & 0x3FFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn pred(self) -> u32 {
        ((self.0 >> 16) & 0x7) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn pred_inv(self) -> bool {
        (self.0 & 0x80000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn abs_b(self) -> bool {
        (self.0 & 0x2000000000000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn neg_b(self) -> bool {
        (self.0 & 0x200000000000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn rro_op(self) -> bool {
        (self.0 & 0x8000000000) != 0
    }
}

/// Decoded `InstRtt` instruction.
#[derive(Clone, Copy)]
#[allow(dead_code)]
pub struct InstRtt(u64);

impl InstRtt {
    /// Creates a new decoder from a raw opcode word.
    #[inline(always)]
    #[must_use]
    pub const fn new(opcode: u64) -> Self {
        Self(opcode)
    }
}

/// Decoded `InstS2r` instruction.
#[derive(Clone, Copy)]
pub struct InstS2r(u64);

impl InstS2r {
    /// Creates a new decoder from a raw opcode word.
    #[inline(always)]
    #[must_use]
    pub const fn new(opcode: u64) -> Self {
        Self(opcode)
    }
    #[inline(always)]
    #[must_use]
    pub fn dest(self) -> u32 {
        (self.0 & 0xFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn pred(self) -> u32 {
        ((self.0 >> 16) & 0x7) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn pred_inv(self) -> bool {
        (self.0 & 0x80000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn s_reg(self) -> super::operand_enums::SReg {
        super::operand_enums::SReg::from(((self.0 >> 20) & 0xFF) as u8)
    }
}

/// Decoded `InstSam` instruction.
#[derive(Clone, Copy)]
#[allow(dead_code)]
pub struct InstSam(u64);

impl InstSam {
    /// Creates a new decoder from a raw opcode word.
    #[inline(always)]
    #[must_use]
    pub const fn new(opcode: u64) -> Self {
        Self(opcode)
    }
}

/// Decoded `InstSelR` instruction.
#[derive(Clone, Copy)]
pub struct InstSelR(u64);

impl InstSelR {
    /// Creates a new decoder from a raw opcode word.
    #[inline(always)]
    #[must_use]
    pub const fn new(opcode: u64) -> Self {
        Self(opcode)
    }
    #[inline(always)]
    #[must_use]
    pub fn dest(self) -> u32 {
        (self.0 & 0xFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn src_a(self) -> u32 {
        ((self.0 >> 8) & 0xFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn src_b(self) -> u32 {
        ((self.0 >> 20) & 0xFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn pred(self) -> u32 {
        ((self.0 >> 16) & 0x7) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn pred_inv(self) -> bool {
        (self.0 & 0x80000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn src_pred(self) -> u32 {
        ((self.0 >> 39) & 0x7) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn src_pred_inv(self) -> bool {
        (self.0 & 0x40000000000) != 0
    }
}

/// Decoded `InstSelI` instruction.
#[derive(Clone, Copy)]
pub struct InstSelI(u64);

impl InstSelI {
    /// Creates a new decoder from a raw opcode word.
    #[inline(always)]
    #[must_use]
    pub const fn new(opcode: u64) -> Self {
        Self(opcode)
    }
    #[inline(always)]
    #[must_use]
    pub fn dest(self) -> u32 {
        (self.0 & 0xFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn src_a(self) -> u32 {
        ((self.0 >> 8) & 0xFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn imm20(self) -> u32 {
        (((self.0 >> 37) & 0x80000) | ((self.0 >> 20) & 0x7FFFF)) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn pred(self) -> u32 {
        ((self.0 >> 16) & 0x7) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn pred_inv(self) -> bool {
        (self.0 & 0x80000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn src_pred(self) -> u32 {
        ((self.0 >> 39) & 0x7) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn src_pred_inv(self) -> bool {
        (self.0 & 0x40000000000) != 0
    }
}

/// Decoded `InstSelC` instruction.
#[derive(Clone, Copy)]
pub struct InstSelC(u64);

impl InstSelC {
    /// Creates a new decoder from a raw opcode word.
    #[inline(always)]
    #[must_use]
    pub const fn new(opcode: u64) -> Self {
        Self(opcode)
    }
    #[inline(always)]
    #[must_use]
    pub fn dest(self) -> u32 {
        (self.0 & 0xFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn src_a(self) -> u32 {
        ((self.0 >> 8) & 0xFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn cbuf_slot(self) -> u32 {
        ((self.0 >> 34) & 0x1F) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn cbuf_offset(self) -> u32 {
        ((self.0 >> 20) & 0x3FFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn pred(self) -> u32 {
        ((self.0 >> 16) & 0x7) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn pred_inv(self) -> bool {
        (self.0 & 0x80000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn src_pred(self) -> u32 {
        ((self.0 >> 39) & 0x7) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn src_pred_inv(self) -> bool {
        (self.0 & 0x40000000000) != 0
    }
}

/// Decoded `InstSetcrsptr` instruction.
#[derive(Clone, Copy)]
pub struct InstSetcrsptr(u64);

impl InstSetcrsptr {
    /// Creates a new decoder from a raw opcode word.
    #[inline(always)]
    #[must_use]
    pub const fn new(opcode: u64) -> Self {
        Self(opcode)
    }
    #[inline(always)]
    #[must_use]
    pub fn src_a(self) -> u32 {
        ((self.0 >> 8) & 0xFF) as u32
    }
}

/// Decoded `InstSetlmembase` instruction.
#[derive(Clone, Copy)]
pub struct InstSetlmembase(u64);

impl InstSetlmembase {
    /// Creates a new decoder from a raw opcode word.
    #[inline(always)]
    #[must_use]
    pub const fn new(opcode: u64) -> Self {
        Self(opcode)
    }
    #[inline(always)]
    #[must_use]
    pub fn src_a(self) -> u32 {
        ((self.0 >> 8) & 0xFF) as u32
    }
}

/// Decoded `InstShfLR` instruction.
#[derive(Clone, Copy)]
pub struct InstShfLR(u64);

impl InstShfLR {
    /// Creates a new decoder from a raw opcode word.
    #[inline(always)]
    #[must_use]
    pub const fn new(opcode: u64) -> Self {
        Self(opcode)
    }
    #[inline(always)]
    #[must_use]
    pub fn dest(self) -> u32 {
        (self.0 & 0xFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn src_a(self) -> u32 {
        ((self.0 >> 8) & 0xFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn src_b(self) -> u32 {
        ((self.0 >> 20) & 0xFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn src_c(self) -> u32 {
        ((self.0 >> 39) & 0xFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn pred(self) -> u32 {
        ((self.0 >> 16) & 0x7) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn pred_inv(self) -> bool {
        (self.0 & 0x80000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn write_cc(self) -> bool {
        (self.0 & 0x800000000000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn m(self) -> bool {
        (self.0 & 0x4000000000000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn x_mode_shf(self) -> super::operand_enums::XModeShf {
        super::operand_enums::XModeShf::from(((self.0 >> 48) & 0x3) as u8)
    }
    #[inline(always)]
    #[must_use]
    pub fn max_shift(self) -> super::operand_enums::MaxShift {
        super::operand_enums::MaxShift::from(((self.0 >> 37) & 0x3) as u8)
    }
}

/// Decoded `InstShfRR` instruction.
#[derive(Clone, Copy)]
pub struct InstShfRR(u64);

impl InstShfRR {
    /// Creates a new decoder from a raw opcode word.
    #[inline(always)]
    #[must_use]
    pub const fn new(opcode: u64) -> Self {
        Self(opcode)
    }
    #[inline(always)]
    #[must_use]
    pub fn dest(self) -> u32 {
        (self.0 & 0xFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn src_a(self) -> u32 {
        ((self.0 >> 8) & 0xFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn src_b(self) -> u32 {
        ((self.0 >> 20) & 0xFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn src_c(self) -> u32 {
        ((self.0 >> 39) & 0xFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn pred(self) -> u32 {
        ((self.0 >> 16) & 0x7) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn pred_inv(self) -> bool {
        (self.0 & 0x80000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn write_cc(self) -> bool {
        (self.0 & 0x800000000000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn m(self) -> bool {
        (self.0 & 0x4000000000000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn x_mode_shf(self) -> super::operand_enums::XModeShf {
        super::operand_enums::XModeShf::from(((self.0 >> 48) & 0x3) as u8)
    }
    #[inline(always)]
    #[must_use]
    pub fn max_shift(self) -> super::operand_enums::MaxShift {
        super::operand_enums::MaxShift::from(((self.0 >> 37) & 0x3) as u8)
    }
}

/// Decoded `InstShfLI` instruction.
#[derive(Clone, Copy)]
pub struct InstShfLI(u64);

impl InstShfLI {
    /// Creates a new decoder from a raw opcode word.
    #[inline(always)]
    #[must_use]
    pub const fn new(opcode: u64) -> Self {
        Self(opcode)
    }
    #[inline(always)]
    #[must_use]
    pub fn dest(self) -> u32 {
        (self.0 & 0xFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn src_a(self) -> u32 {
        ((self.0 >> 8) & 0xFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn src_c(self) -> u32 {
        ((self.0 >> 39) & 0xFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn pred(self) -> u32 {
        ((self.0 >> 16) & 0x7) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn pred_inv(self) -> bool {
        (self.0 & 0x80000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn write_cc(self) -> bool {
        (self.0 & 0x800000000000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn m(self) -> bool {
        (self.0 & 0x4000000000000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn x_mode_shf(self) -> super::operand_enums::XModeShf {
        super::operand_enums::XModeShf::from(((self.0 >> 48) & 0x3) as u8)
    }
    #[inline(always)]
    #[must_use]
    pub fn max_shift(self) -> super::operand_enums::MaxShift {
        super::operand_enums::MaxShift::from(((self.0 >> 37) & 0x3) as u8)
    }
    #[inline(always)]
    #[must_use]
    pub fn imm6(self) -> u32 {
        ((self.0 >> 20) & 0x3F) as u32
    }
}

/// Decoded `InstShfRI` instruction.
#[derive(Clone, Copy)]
pub struct InstShfRI(u64);

impl InstShfRI {
    /// Creates a new decoder from a raw opcode word.
    #[inline(always)]
    #[must_use]
    pub const fn new(opcode: u64) -> Self {
        Self(opcode)
    }
    #[inline(always)]
    #[must_use]
    pub fn dest(self) -> u32 {
        (self.0 & 0xFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn src_a(self) -> u32 {
        ((self.0 >> 8) & 0xFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn src_c(self) -> u32 {
        ((self.0 >> 39) & 0xFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn pred(self) -> u32 {
        ((self.0 >> 16) & 0x7) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn pred_inv(self) -> bool {
        (self.0 & 0x80000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn write_cc(self) -> bool {
        (self.0 & 0x800000000000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn m(self) -> bool {
        (self.0 & 0x4000000000000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn x_mode_shf(self) -> super::operand_enums::XModeShf {
        super::operand_enums::XModeShf::from(((self.0 >> 48) & 0x3) as u8)
    }
    #[inline(always)]
    #[must_use]
    pub fn max_shift(self) -> super::operand_enums::MaxShift {
        super::operand_enums::MaxShift::from(((self.0 >> 37) & 0x3) as u8)
    }
    #[inline(always)]
    #[must_use]
    pub fn imm6(self) -> u32 {
        ((self.0 >> 20) & 0x3F) as u32
    }
}

/// Decoded `InstShfl` instruction.
#[derive(Clone, Copy)]
pub struct InstShfl(u64);

impl InstShfl {
    /// Creates a new decoder from a raw opcode word.
    #[inline(always)]
    #[must_use]
    pub const fn new(opcode: u64) -> Self {
        Self(opcode)
    }
    #[inline(always)]
    #[must_use]
    pub fn dest(self) -> u32 {
        (self.0 & 0xFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn src_a(self) -> u32 {
        ((self.0 >> 8) & 0xFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn src_b(self) -> u32 {
        ((self.0 >> 20) & 0xFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn src_c(self) -> u32 {
        ((self.0 >> 39) & 0xFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn src_b_imm(self) -> u32 {
        ((self.0 >> 20) & 0x1F) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn src_c_imm(self) -> u32 {
        ((self.0 >> 34) & 0x1FFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn pred(self) -> u32 {
        ((self.0 >> 16) & 0x7) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn pred_inv(self) -> bool {
        (self.0 & 0x80000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn shfl_mode(self) -> super::operand_enums::ShflMode {
        unsafe { core::mem::transmute(((self.0 >> 30) & 0x3) as u8) }
    }
    #[inline(always)]
    #[must_use]
    pub fn c_fix_shfl(self) -> bool {
        (self.0 & 0x20000000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn b_fix_shfl(self) -> bool {
        (self.0 & 0x10000000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn dest_pred(self) -> u32 {
        ((self.0 >> 48) & 0x7) as u32
    }
}

/// Decoded `InstShlR` instruction.
#[derive(Clone, Copy)]
pub struct InstShlR(u64);

impl InstShlR {
    /// Creates a new decoder from a raw opcode word.
    #[inline(always)]
    #[must_use]
    pub const fn new(opcode: u64) -> Self {
        Self(opcode)
    }
    #[inline(always)]
    #[must_use]
    pub fn dest(self) -> u32 {
        (self.0 & 0xFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn src_a(self) -> u32 {
        ((self.0 >> 8) & 0xFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn src_b(self) -> u32 {
        ((self.0 >> 20) & 0xFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn pred(self) -> u32 {
        ((self.0 >> 16) & 0x7) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn pred_inv(self) -> bool {
        (self.0 & 0x80000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn write_cc(self) -> bool {
        (self.0 & 0x800000000000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn x(self) -> bool {
        (self.0 & 0x80000000000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn m(self) -> bool {
        (self.0 & 0x8000000000) != 0
    }
}

/// Decoded `InstShlI` instruction.
#[derive(Clone, Copy)]
pub struct InstShlI(u64);

impl InstShlI {
    /// Creates a new decoder from a raw opcode word.
    #[inline(always)]
    #[must_use]
    pub const fn new(opcode: u64) -> Self {
        Self(opcode)
    }
    #[inline(always)]
    #[must_use]
    pub fn dest(self) -> u32 {
        (self.0 & 0xFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn src_a(self) -> u32 {
        ((self.0 >> 8) & 0xFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn imm20(self) -> u32 {
        (((self.0 >> 37) & 0x80000) | ((self.0 >> 20) & 0x7FFFF)) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn pred(self) -> u32 {
        ((self.0 >> 16) & 0x7) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn pred_inv(self) -> bool {
        (self.0 & 0x80000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn write_cc(self) -> bool {
        (self.0 & 0x800000000000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn x(self) -> bool {
        (self.0 & 0x80000000000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn m(self) -> bool {
        (self.0 & 0x8000000000) != 0
    }
}

/// Decoded `InstShlC` instruction.
#[derive(Clone, Copy)]
pub struct InstShlC(u64);

impl InstShlC {
    /// Creates a new decoder from a raw opcode word.
    #[inline(always)]
    #[must_use]
    pub const fn new(opcode: u64) -> Self {
        Self(opcode)
    }
    #[inline(always)]
    #[must_use]
    pub fn dest(self) -> u32 {
        (self.0 & 0xFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn src_a(self) -> u32 {
        ((self.0 >> 8) & 0xFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn cbuf_slot(self) -> u32 {
        ((self.0 >> 34) & 0x1F) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn cbuf_offset(self) -> u32 {
        ((self.0 >> 20) & 0x3FFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn pred(self) -> u32 {
        ((self.0 >> 16) & 0x7) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn pred_inv(self) -> bool {
        (self.0 & 0x80000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn write_cc(self) -> bool {
        (self.0 & 0x800000000000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn x(self) -> bool {
        (self.0 & 0x80000000000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn m(self) -> bool {
        (self.0 & 0x8000000000) != 0
    }
}

/// Decoded `InstShrR` instruction.
#[derive(Clone, Copy)]
pub struct InstShrR(u64);

impl InstShrR {
    /// Creates a new decoder from a raw opcode word.
    #[inline(always)]
    #[must_use]
    pub const fn new(opcode: u64) -> Self {
        Self(opcode)
    }
    #[inline(always)]
    #[must_use]
    pub fn dest(self) -> u32 {
        (self.0 & 0xFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn src_a(self) -> u32 {
        ((self.0 >> 8) & 0xFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn src_b(self) -> u32 {
        ((self.0 >> 20) & 0xFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn pred(self) -> u32 {
        ((self.0 >> 16) & 0x7) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn pred_inv(self) -> bool {
        (self.0 & 0x80000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn write_cc(self) -> bool {
        (self.0 & 0x800000000000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn signed(self) -> bool {
        (self.0 & 0x1000000000000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn x_mode(self) -> super::operand_enums::XMode {
        super::operand_enums::XMode::from(((self.0 >> 43) & 0x3) as u8)
    }
    #[inline(always)]
    #[must_use]
    pub fn brev(self) -> bool {
        (self.0 & 0x10000000000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn m(self) -> bool {
        (self.0 & 0x8000000000) != 0
    }
}

/// Decoded `InstShrI` instruction.
#[derive(Clone, Copy)]
pub struct InstShrI(u64);

impl InstShrI {
    /// Creates a new decoder from a raw opcode word.
    #[inline(always)]
    #[must_use]
    pub const fn new(opcode: u64) -> Self {
        Self(opcode)
    }
    #[inline(always)]
    #[must_use]
    pub fn dest(self) -> u32 {
        (self.0 & 0xFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn src_a(self) -> u32 {
        ((self.0 >> 8) & 0xFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn imm20(self) -> u32 {
        (((self.0 >> 37) & 0x80000) | ((self.0 >> 20) & 0x7FFFF)) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn pred(self) -> u32 {
        ((self.0 >> 16) & 0x7) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn pred_inv(self) -> bool {
        (self.0 & 0x80000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn write_cc(self) -> bool {
        (self.0 & 0x800000000000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn signed(self) -> bool {
        (self.0 & 0x1000000000000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn x_mode(self) -> super::operand_enums::XMode {
        super::operand_enums::XMode::from(((self.0 >> 43) & 0x3) as u8)
    }
    #[inline(always)]
    #[must_use]
    pub fn brev(self) -> bool {
        (self.0 & 0x10000000000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn m(self) -> bool {
        (self.0 & 0x8000000000) != 0
    }
}

/// Decoded `InstShrC` instruction.
#[derive(Clone, Copy)]
pub struct InstShrC(u64);

impl InstShrC {
    /// Creates a new decoder from a raw opcode word.
    #[inline(always)]
    #[must_use]
    pub const fn new(opcode: u64) -> Self {
        Self(opcode)
    }
    #[inline(always)]
    #[must_use]
    pub fn dest(self) -> u32 {
        (self.0 & 0xFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn src_a(self) -> u32 {
        ((self.0 >> 8) & 0xFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn cbuf_slot(self) -> u32 {
        ((self.0 >> 34) & 0x1F) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn cbuf_offset(self) -> u32 {
        ((self.0 >> 20) & 0x3FFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn pred(self) -> u32 {
        ((self.0 >> 16) & 0x7) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn pred_inv(self) -> bool {
        (self.0 & 0x80000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn write_cc(self) -> bool {
        (self.0 & 0x800000000000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn signed(self) -> bool {
        (self.0 & 0x1000000000000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn x_mode(self) -> super::operand_enums::XMode {
        super::operand_enums::XMode::from(((self.0 >> 43) & 0x3) as u8)
    }
    #[inline(always)]
    #[must_use]
    pub fn brev(self) -> bool {
        (self.0 & 0x10000000000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn m(self) -> bool {
        (self.0 & 0x8000000000) != 0
    }
}

/// Decoded `InstSsy` instruction.
#[derive(Clone, Copy)]
pub struct InstSsy(u64);

impl InstSsy {
    /// Creates a new decoder from a raw opcode word.
    #[inline(always)]
    #[must_use]
    pub const fn new(opcode: u64) -> Self {
        Self(opcode)
    }
    #[inline(always)]
    #[must_use]
    pub fn imm24(self) -> u32 {
        ((self.0 >> 20) & 0xFFFFFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn ca(self) -> bool {
        (self.0 & 0x20) != 0
    }
}

/// Decoded `InstSt` instruction.
#[derive(Clone, Copy)]
pub struct InstSt(u64);

impl InstSt {
    /// Creates a new decoder from a raw opcode word.
    #[inline(always)]
    #[must_use]
    pub const fn new(opcode: u64) -> Self {
        Self(opcode)
    }
    #[inline(always)]
    #[must_use]
    pub fn dest(self) -> u32 {
        (self.0 & 0xFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn src_a(self) -> u32 {
        ((self.0 >> 8) & 0xFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn pred(self) -> u32 {
        ((self.0 >> 16) & 0x7) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn pred_inv(self) -> bool {
        (self.0 & 0x80000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn src_pred(self) -> u32 {
        ((self.0 >> 58) & 0x7) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn cache_op(self) -> super::operand_enums::CacheOpSt {
        unsafe { core::mem::transmute(((self.0 >> 56) & 0x3) as u8) }
    }
    #[inline(always)]
    #[must_use]
    pub fn ls_size(self) -> super::operand_enums::LsSize {
        unsafe { core::mem::transmute(((self.0 >> 53) & 0x7) as u8) }
    }
    #[inline(always)]
    #[must_use]
    pub fn e(self) -> bool {
        (self.0 & 0x10000000000000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn imm32(self) -> u32 {
        (self.0 >> 20) as u32
    }
}

/// Decoded `InstStg` instruction.
#[derive(Clone, Copy)]
pub struct InstStg(u64);

impl InstStg {
    /// Creates a new decoder from a raw opcode word.
    #[inline(always)]
    #[must_use]
    pub const fn new(opcode: u64) -> Self {
        Self(opcode)
    }
    #[inline(always)]
    #[must_use]
    pub fn dest(self) -> u32 {
        (self.0 & 0xFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn src_a(self) -> u32 {
        ((self.0 >> 8) & 0xFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn pred(self) -> u32 {
        ((self.0 >> 16) & 0x7) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn pred_inv(self) -> bool {
        (self.0 & 0x80000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn ls_size(self) -> super::operand_enums::LsSize2 {
        super::operand_enums::LsSize2::from(((self.0 >> 48) & 0x7) as u8)
    }
    #[inline(always)]
    #[must_use]
    pub fn cache_op(self) -> super::operand_enums::CacheOpSt {
        unsafe { core::mem::transmute(((self.0 >> 46) & 0x3) as u8) }
    }
    #[inline(always)]
    #[must_use]
    pub fn e(self) -> bool {
        (self.0 & 0x200000000000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn imm24(self) -> u32 {
        ((self.0 >> 20) & 0xFFFFFF) as u32
    }
}

/// Decoded `InstStl` instruction.
#[derive(Clone, Copy)]
pub struct InstStl(u64);

impl InstStl {
    /// Creates a new decoder from a raw opcode word.
    #[inline(always)]
    #[must_use]
    pub const fn new(opcode: u64) -> Self {
        Self(opcode)
    }
    #[inline(always)]
    #[must_use]
    pub fn dest(self) -> u32 {
        (self.0 & 0xFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn src_a(self) -> u32 {
        ((self.0 >> 8) & 0xFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn pred(self) -> u32 {
        ((self.0 >> 16) & 0x7) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn pred_inv(self) -> bool {
        (self.0 & 0x80000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn ls_size(self) -> super::operand_enums::LsSize2 {
        super::operand_enums::LsSize2::from(((self.0 >> 48) & 0x7) as u8)
    }
    #[inline(always)]
    #[must_use]
    pub fn cache_op(self) -> super::operand_enums::CacheOpSt {
        unsafe { core::mem::transmute(((self.0 >> 44) & 0x3) as u8) }
    }
    #[inline(always)]
    #[must_use]
    pub fn imm24(self) -> u32 {
        ((self.0 >> 20) & 0xFFFFFF) as u32
    }
}

/// Decoded `InstStp` instruction.
#[derive(Clone, Copy)]
pub struct InstStp(u64);

impl InstStp {
    /// Creates a new decoder from a raw opcode word.
    #[inline(always)]
    #[must_use]
    pub const fn new(opcode: u64) -> Self {
        Self(opcode)
    }
    #[inline(always)]
    #[must_use]
    pub fn wait(self) -> bool {
        (self.0 & 0x80000000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn imm8(self) -> u32 {
        ((self.0 >> 20) & 0xFF) as u32
    }
}

/// Decoded `InstSts` instruction.
#[derive(Clone, Copy)]
pub struct InstSts(u64);

impl InstSts {
    /// Creates a new decoder from a raw opcode word.
    #[inline(always)]
    #[must_use]
    pub const fn new(opcode: u64) -> Self {
        Self(opcode)
    }
    #[inline(always)]
    #[must_use]
    pub fn dest(self) -> u32 {
        (self.0 & 0xFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn src_a(self) -> u32 {
        ((self.0 >> 8) & 0xFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn pred(self) -> u32 {
        ((self.0 >> 16) & 0x7) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn pred_inv(self) -> bool {
        (self.0 & 0x80000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn ls_size(self) -> super::operand_enums::LsSize2 {
        super::operand_enums::LsSize2::from(((self.0 >> 48) & 0x7) as u8)
    }
    #[inline(always)]
    #[must_use]
    pub fn imm24(self) -> u32 {
        ((self.0 >> 20) & 0xFFFFFF) as u32
    }
}

/// Decoded `InstSuatomB` instruction.
#[derive(Clone, Copy)]
pub struct InstSuatomB(u64);

impl InstSuatomB {
    /// Creates a new decoder from a raw opcode word.
    #[inline(always)]
    #[must_use]
    pub const fn new(opcode: u64) -> Self {
        Self(opcode)
    }
    #[inline(always)]
    #[must_use]
    pub fn dest(self) -> u32 {
        (self.0 & 0xFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn src_a(self) -> u32 {
        ((self.0 >> 8) & 0xFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn src_b(self) -> u32 {
        ((self.0 >> 20) & 0xFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn src_c(self) -> u32 {
        ((self.0 >> 39) & 0xFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn pred(self) -> u32 {
        ((self.0 >> 16) & 0x7) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn pred_inv(self) -> bool {
        (self.0 & 0x80000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn clamp(self) -> super::operand_enums::Clamp {
        super::operand_enums::Clamp::from(((self.0 >> 49) & 0x3) as u8)
    }
    #[inline(always)]
    #[must_use]
    pub fn size(self) -> super::operand_enums::SuatomSize {
        unsafe { core::mem::transmute(((self.0 >> 36) & 0x7) as u8) }
    }
    #[inline(always)]
    #[must_use]
    pub fn dim(self) -> super::operand_enums::SuDim {
        super::operand_enums::SuDim::from(((self.0 >> 33) & 0x7) as u8)
    }
    #[inline(always)]
    #[must_use]
    pub fn op(self) -> super::operand_enums::SuatomOp {
        super::operand_enums::SuatomOp::from(((self.0 >> 29) & 0xF) as u8)
    }
    #[inline(always)]
    #[must_use]
    pub fn ba(self) -> bool {
        (self.0 & 0x10000000) != 0
    }
}

/// Decoded `InstSuatom` instruction.
#[derive(Clone, Copy)]
pub struct InstSuatom(u64);

impl InstSuatom {
    /// Creates a new decoder from a raw opcode word.
    #[inline(always)]
    #[must_use]
    pub const fn new(opcode: u64) -> Self {
        Self(opcode)
    }
    #[inline(always)]
    #[must_use]
    pub fn dest(self) -> u32 {
        (self.0 & 0xFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn src_a(self) -> u32 {
        ((self.0 >> 8) & 0xFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn src_b(self) -> u32 {
        ((self.0 >> 20) & 0xFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn pred(self) -> u32 {
        ((self.0 >> 16) & 0x7) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn pred_inv(self) -> bool {
        (self.0 & 0x80000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn size(self) -> super::operand_enums::SuatomSize {
        unsafe { core::mem::transmute(((self.0 >> 51) & 0x7) as u8) }
    }
    #[inline(always)]
    #[must_use]
    pub fn clamp(self) -> super::operand_enums::Clamp {
        super::operand_enums::Clamp::from(((self.0 >> 49) & 0x3) as u8)
    }
    #[inline(always)]
    #[must_use]
    pub fn tid_b(self) -> u32 {
        ((self.0 >> 36) & 0x1FFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn dim(self) -> super::operand_enums::SuDim {
        super::operand_enums::SuDim::from(((self.0 >> 33) & 0x7) as u8)
    }
    #[inline(always)]
    #[must_use]
    pub fn op(self) -> super::operand_enums::SuatomOp {
        super::operand_enums::SuatomOp::from(((self.0 >> 29) & 0xF) as u8)
    }
    #[inline(always)]
    #[must_use]
    pub fn ba(self) -> bool {
        (self.0 & 0x10000000) != 0
    }
}

/// Decoded `InstSuatomB2` instruction.
#[derive(Clone, Copy)]
pub struct InstSuatomB2(u64);

impl InstSuatomB2 {
    /// Creates a new decoder from a raw opcode word.
    #[inline(always)]
    #[must_use]
    pub const fn new(opcode: u64) -> Self {
        Self(opcode)
    }
    #[inline(always)]
    #[must_use]
    pub fn dest(self) -> u32 {
        (self.0 & 0xFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn src_a(self) -> u32 {
        ((self.0 >> 8) & 0xFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn src_b(self) -> u32 {
        ((self.0 >> 20) & 0xFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn src_c(self) -> u32 {
        ((self.0 >> 39) & 0xFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn pred(self) -> u32 {
        ((self.0 >> 16) & 0x7) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn pred_inv(self) -> bool {
        (self.0 & 0x80000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn dest_pred(self) -> u32 {
        ((self.0 >> 51) & 0x7) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn clamp(self) -> super::operand_enums::Clamp {
        super::operand_enums::Clamp::from(((self.0 >> 49) & 0x3) as u8)
    }
    #[inline(always)]
    #[must_use]
    pub fn size(self) -> super::operand_enums::SuatomSize {
        unsafe { core::mem::transmute(((self.0 >> 36) & 0x7) as u8) }
    }
    #[inline(always)]
    #[must_use]
    pub fn dim(self) -> super::operand_enums::SuDim {
        super::operand_enums::SuDim::from(((self.0 >> 33) & 0x7) as u8)
    }
    #[inline(always)]
    #[must_use]
    pub fn op(self) -> super::operand_enums::SuatomOp {
        super::operand_enums::SuatomOp::from(((self.0 >> 29) & 0xF) as u8)
    }
    #[inline(always)]
    #[must_use]
    pub fn ba(self) -> bool {
        (self.0 & 0x10000000) != 0
    }
}

/// Decoded `InstSuatomCasB` instruction.
#[derive(Clone, Copy)]
pub struct InstSuatomCasB(u64);

impl InstSuatomCasB {
    /// Creates a new decoder from a raw opcode word.
    #[inline(always)]
    #[must_use]
    pub const fn new(opcode: u64) -> Self {
        Self(opcode)
    }
    #[inline(always)]
    #[must_use]
    pub fn dest(self) -> u32 {
        (self.0 & 0xFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn src_a(self) -> u32 {
        ((self.0 >> 8) & 0xFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn src_b(self) -> u32 {
        ((self.0 >> 20) & 0xFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn src_c(self) -> u32 {
        ((self.0 >> 39) & 0xFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn pred(self) -> u32 {
        ((self.0 >> 16) & 0x7) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn pred_inv(self) -> bool {
        (self.0 & 0x80000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn clamp(self) -> super::operand_enums::Clamp {
        super::operand_enums::Clamp::from(((self.0 >> 49) & 0x3) as u8)
    }
    #[inline(always)]
    #[must_use]
    pub fn size(self) -> super::operand_enums::SuatomSize {
        unsafe { core::mem::transmute(((self.0 >> 36) & 0x7) as u8) }
    }
    #[inline(always)]
    #[must_use]
    pub fn dim(self) -> super::operand_enums::SuDim {
        super::operand_enums::SuDim::from(((self.0 >> 33) & 0x7) as u8)
    }
    #[inline(always)]
    #[must_use]
    pub fn dest_pred(self) -> u32 {
        ((self.0 >> 30) & 0x7) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn ba(self) -> bool {
        (self.0 & 0x10000000) != 0
    }
}

/// Decoded `InstSuatomCas` instruction.
#[derive(Clone, Copy)]
pub struct InstSuatomCas(u64);

impl InstSuatomCas {
    /// Creates a new decoder from a raw opcode word.
    #[inline(always)]
    #[must_use]
    pub const fn new(opcode: u64) -> Self {
        Self(opcode)
    }
    #[inline(always)]
    #[must_use]
    pub fn dest(self) -> u32 {
        (self.0 & 0xFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn src_a(self) -> u32 {
        ((self.0 >> 8) & 0xFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn src_b(self) -> u32 {
        ((self.0 >> 20) & 0xFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn pred(self) -> u32 {
        ((self.0 >> 16) & 0x7) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn pred_inv(self) -> bool {
        (self.0 & 0x80000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn size(self) -> super::operand_enums::SuatomSize {
        unsafe { core::mem::transmute(((self.0 >> 51) & 0x7) as u8) }
    }
    #[inline(always)]
    #[must_use]
    pub fn clamp(self) -> super::operand_enums::Clamp {
        super::operand_enums::Clamp::from(((self.0 >> 49) & 0x3) as u8)
    }
    #[inline(always)]
    #[must_use]
    pub fn tid_b(self) -> u32 {
        ((self.0 >> 36) & 0x1FFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn dim(self) -> super::operand_enums::SuDim {
        super::operand_enums::SuDim::from(((self.0 >> 33) & 0x7) as u8)
    }
    #[inline(always)]
    #[must_use]
    pub fn dest_pred(self) -> u32 {
        ((self.0 >> 30) & 0x7) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn ba(self) -> bool {
        (self.0 & 0x10000000) != 0
    }
}

/// Decoded `InstSuldDB` instruction.
#[derive(Clone, Copy)]
pub struct InstSuldDB(u64);

impl InstSuldDB {
    /// Creates a new decoder from a raw opcode word.
    #[inline(always)]
    #[must_use]
    pub const fn new(opcode: u64) -> Self {
        Self(opcode)
    }
    #[inline(always)]
    #[must_use]
    pub fn dest(self) -> u32 {
        (self.0 & 0xFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn src_a(self) -> u32 {
        ((self.0 >> 8) & 0xFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn src_c(self) -> u32 {
        ((self.0 >> 39) & 0xFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn pred(self) -> u32 {
        ((self.0 >> 16) & 0x7) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn pred_inv(self) -> bool {
        (self.0 & 0x80000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn clamp(self) -> super::operand_enums::Clamp {
        super::operand_enums::Clamp::from(((self.0 >> 49) & 0x3) as u8)
    }
    #[inline(always)]
    #[must_use]
    pub fn dim(self) -> super::operand_enums::SuDim {
        super::operand_enums::SuDim::from(((self.0 >> 33) & 0x7) as u8)
    }
    #[inline(always)]
    #[must_use]
    pub fn dest_pred2(self) -> u32 {
        ((self.0 >> 30) & 0x7) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn cache_op(self) -> super::operand_enums::CacheOpLd {
        unsafe { core::mem::transmute(((self.0 >> 24) & 0x3) as u8) }
    }
    #[inline(always)]
    #[must_use]
    pub fn ba(self) -> bool {
        (self.0 & 0x800000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn size(self) -> super::operand_enums::SuSize {
        unsafe { core::mem::transmute(((self.0 >> 20) & 0x7) as u8) }
    }
}

/// Decoded `InstSuldD` instruction.
#[derive(Clone, Copy)]
pub struct InstSuldD(u64);

impl InstSuldD {
    /// Creates a new decoder from a raw opcode word.
    #[inline(always)]
    #[must_use]
    pub const fn new(opcode: u64) -> Self {
        Self(opcode)
    }
    #[inline(always)]
    #[must_use]
    pub fn dest(self) -> u32 {
        (self.0 & 0xFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn src_a(self) -> u32 {
        ((self.0 >> 8) & 0xFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn pred(self) -> u32 {
        ((self.0 >> 16) & 0x7) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn pred_inv(self) -> bool {
        (self.0 & 0x80000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn clamp(self) -> super::operand_enums::Clamp {
        super::operand_enums::Clamp::from(((self.0 >> 49) & 0x3) as u8)
    }
    #[inline(always)]
    #[must_use]
    pub fn tid_b(self) -> u32 {
        ((self.0 >> 36) & 0x1FFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn dim(self) -> super::operand_enums::SuDim {
        super::operand_enums::SuDim::from(((self.0 >> 33) & 0x7) as u8)
    }
    #[inline(always)]
    #[must_use]
    pub fn dest_pred2(self) -> u32 {
        ((self.0 >> 30) & 0x7) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn cache_op(self) -> super::operand_enums::CacheOpLd {
        unsafe { core::mem::transmute(((self.0 >> 24) & 0x3) as u8) }
    }
    #[inline(always)]
    #[must_use]
    pub fn ba(self) -> bool {
        (self.0 & 0x800000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn size(self) -> super::operand_enums::SuSize {
        unsafe { core::mem::transmute(((self.0 >> 20) & 0x7) as u8) }
    }
}

/// Decoded `InstSuldB` instruction.
#[derive(Clone, Copy)]
pub struct InstSuldB(u64);

impl InstSuldB {
    /// Creates a new decoder from a raw opcode word.
    #[inline(always)]
    #[must_use]
    pub const fn new(opcode: u64) -> Self {
        Self(opcode)
    }
    #[inline(always)]
    #[must_use]
    pub fn dest(self) -> u32 {
        (self.0 & 0xFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn src_a(self) -> u32 {
        ((self.0 >> 8) & 0xFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn src_c(self) -> u32 {
        ((self.0 >> 39) & 0xFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn pred(self) -> u32 {
        ((self.0 >> 16) & 0x7) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn pred_inv(self) -> bool {
        (self.0 & 0x80000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn clamp(self) -> super::operand_enums::Clamp {
        super::operand_enums::Clamp::from(((self.0 >> 49) & 0x3) as u8)
    }
    #[inline(always)]
    #[must_use]
    pub fn dim(self) -> super::operand_enums::SuDim {
        super::operand_enums::SuDim::from(((self.0 >> 33) & 0x7) as u8)
    }
    #[inline(always)]
    #[must_use]
    pub fn dest_pred2(self) -> u32 {
        ((self.0 >> 30) & 0x7) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn cache_op(self) -> super::operand_enums::CacheOpLd {
        unsafe { core::mem::transmute(((self.0 >> 24) & 0x3) as u8) }
    }
    #[inline(always)]
    #[must_use]
    pub fn rgba(self) -> super::operand_enums::SuRgba {
        super::operand_enums::SuRgba::from(((self.0 >> 20) & 0xF) as u8)
    }
}

/// Decoded `InstSuld` instruction.
#[derive(Clone, Copy)]
pub struct InstSuld(u64);

impl InstSuld {
    /// Creates a new decoder from a raw opcode word.
    #[inline(always)]
    #[must_use]
    pub const fn new(opcode: u64) -> Self {
        Self(opcode)
    }
    #[inline(always)]
    #[must_use]
    pub fn dest(self) -> u32 {
        (self.0 & 0xFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn src_a(self) -> u32 {
        ((self.0 >> 8) & 0xFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn pred(self) -> u32 {
        ((self.0 >> 16) & 0x7) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn pred_inv(self) -> bool {
        (self.0 & 0x80000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn clamp(self) -> super::operand_enums::Clamp {
        super::operand_enums::Clamp::from(((self.0 >> 49) & 0x3) as u8)
    }
    #[inline(always)]
    #[must_use]
    pub fn tid_b(self) -> u32 {
        ((self.0 >> 36) & 0x1FFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn dim(self) -> super::operand_enums::SuDim {
        super::operand_enums::SuDim::from(((self.0 >> 33) & 0x7) as u8)
    }
    #[inline(always)]
    #[must_use]
    pub fn dest_pred2(self) -> u32 {
        ((self.0 >> 30) & 0x7) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn cache_op(self) -> super::operand_enums::CacheOpLd {
        unsafe { core::mem::transmute(((self.0 >> 24) & 0x3) as u8) }
    }
    #[inline(always)]
    #[must_use]
    pub fn rgba(self) -> super::operand_enums::SuRgba {
        super::operand_enums::SuRgba::from(((self.0 >> 20) & 0xF) as u8)
    }
}

/// Decoded `InstSuredB` instruction.
#[derive(Clone, Copy)]
pub struct InstSuredB(u64);

impl InstSuredB {
    /// Creates a new decoder from a raw opcode word.
    #[inline(always)]
    #[must_use]
    pub const fn new(opcode: u64) -> Self {
        Self(opcode)
    }
    #[inline(always)]
    #[must_use]
    pub fn dest(self) -> u32 {
        (self.0 & 0xFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn src_a(self) -> u32 {
        ((self.0 >> 8) & 0xFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn src_c(self) -> u32 {
        ((self.0 >> 39) & 0xFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn pred(self) -> u32 {
        ((self.0 >> 16) & 0x7) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn pred_inv(self) -> bool {
        (self.0 & 0x80000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn clamp(self) -> super::operand_enums::Clamp {
        super::operand_enums::Clamp::from(((self.0 >> 49) & 0x3) as u8)
    }
    #[inline(always)]
    #[must_use]
    pub fn dim(self) -> super::operand_enums::SuDim {
        super::operand_enums::SuDim::from(((self.0 >> 33) & 0x7) as u8)
    }
    #[inline(always)]
    #[must_use]
    pub fn op(self) -> super::operand_enums::RedOp {
        unsafe { core::mem::transmute(((self.0 >> 24) & 0x7) as u8) }
    }
    #[inline(always)]
    #[must_use]
    pub fn ba(self) -> bool {
        (self.0 & 0x800000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn size(self) -> super::operand_enums::SuatomSize {
        unsafe { core::mem::transmute(((self.0 >> 20) & 0x7) as u8) }
    }
}

/// Decoded `InstSured` instruction.
#[derive(Clone, Copy)]
pub struct InstSured(u64);

impl InstSured {
    /// Creates a new decoder from a raw opcode word.
    #[inline(always)]
    #[must_use]
    pub const fn new(opcode: u64) -> Self {
        Self(opcode)
    }
    #[inline(always)]
    #[must_use]
    pub fn dest(self) -> u32 {
        (self.0 & 0xFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn src_a(self) -> u32 {
        ((self.0 >> 8) & 0xFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn pred(self) -> u32 {
        ((self.0 >> 16) & 0x7) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn pred_inv(self) -> bool {
        (self.0 & 0x80000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn clamp(self) -> super::operand_enums::Clamp {
        super::operand_enums::Clamp::from(((self.0 >> 49) & 0x3) as u8)
    }
    #[inline(always)]
    #[must_use]
    pub fn tid_b(self) -> u32 {
        ((self.0 >> 36) & 0x1FFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn dim(self) -> super::operand_enums::SuDim {
        super::operand_enums::SuDim::from(((self.0 >> 33) & 0x7) as u8)
    }
    #[inline(always)]
    #[must_use]
    pub fn op(self) -> super::operand_enums::RedOp {
        unsafe { core::mem::transmute(((self.0 >> 24) & 0x7) as u8) }
    }
    #[inline(always)]
    #[must_use]
    pub fn ba(self) -> bool {
        (self.0 & 0x800000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn size(self) -> super::operand_enums::SuatomSize {
        unsafe { core::mem::transmute(((self.0 >> 20) & 0x7) as u8) }
    }
}

/// Decoded `InstSustDB` instruction.
#[derive(Clone, Copy)]
pub struct InstSustDB(u64);

impl InstSustDB {
    /// Creates a new decoder from a raw opcode word.
    #[inline(always)]
    #[must_use]
    pub const fn new(opcode: u64) -> Self {
        Self(opcode)
    }
    #[inline(always)]
    #[must_use]
    pub fn dest(self) -> u32 {
        (self.0 & 0xFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn src_a(self) -> u32 {
        ((self.0 >> 8) & 0xFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn src_c(self) -> u32 {
        ((self.0 >> 39) & 0xFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn pred(self) -> u32 {
        ((self.0 >> 16) & 0x7) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn pred_inv(self) -> bool {
        (self.0 & 0x80000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn clamp(self) -> super::operand_enums::Clamp {
        super::operand_enums::Clamp::from(((self.0 >> 49) & 0x3) as u8)
    }
    #[inline(always)]
    #[must_use]
    pub fn dim(self) -> super::operand_enums::SuDim {
        super::operand_enums::SuDim::from(((self.0 >> 33) & 0x7) as u8)
    }
    #[inline(always)]
    #[must_use]
    pub fn cache_op(self) -> super::operand_enums::CacheOpSt {
        unsafe { core::mem::transmute(((self.0 >> 24) & 0x3) as u8) }
    }
    #[inline(always)]
    #[must_use]
    pub fn ba(self) -> bool {
        (self.0 & 0x800000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn size(self) -> super::operand_enums::SuSize {
        unsafe { core::mem::transmute(((self.0 >> 20) & 0x7) as u8) }
    }
}

/// Decoded `InstSustD` instruction.
#[derive(Clone, Copy)]
pub struct InstSustD(u64);

impl InstSustD {
    /// Creates a new decoder from a raw opcode word.
    #[inline(always)]
    #[must_use]
    pub const fn new(opcode: u64) -> Self {
        Self(opcode)
    }
    #[inline(always)]
    #[must_use]
    pub fn dest(self) -> u32 {
        (self.0 & 0xFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn src_a(self) -> u32 {
        ((self.0 >> 8) & 0xFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn pred(self) -> u32 {
        ((self.0 >> 16) & 0x7) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn pred_inv(self) -> bool {
        (self.0 & 0x80000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn clamp(self) -> super::operand_enums::Clamp {
        super::operand_enums::Clamp::from(((self.0 >> 49) & 0x3) as u8)
    }
    #[inline(always)]
    #[must_use]
    pub fn tid_b(self) -> u32 {
        ((self.0 >> 36) & 0x1FFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn dim(self) -> super::operand_enums::SuDim {
        super::operand_enums::SuDim::from(((self.0 >> 33) & 0x7) as u8)
    }
    #[inline(always)]
    #[must_use]
    pub fn cache_op(self) -> super::operand_enums::CacheOpSt {
        unsafe { core::mem::transmute(((self.0 >> 24) & 0x3) as u8) }
    }
    #[inline(always)]
    #[must_use]
    pub fn ba(self) -> bool {
        (self.0 & 0x800000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn size(self) -> super::operand_enums::SuSize {
        unsafe { core::mem::transmute(((self.0 >> 20) & 0x7) as u8) }
    }
}

/// Decoded `InstSustB` instruction.
#[derive(Clone, Copy)]
pub struct InstSustB(u64);

impl InstSustB {
    /// Creates a new decoder from a raw opcode word.
    #[inline(always)]
    #[must_use]
    pub const fn new(opcode: u64) -> Self {
        Self(opcode)
    }
    #[inline(always)]
    #[must_use]
    pub fn dest(self) -> u32 {
        (self.0 & 0xFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn src_a(self) -> u32 {
        ((self.0 >> 8) & 0xFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn src_c(self) -> u32 {
        ((self.0 >> 39) & 0xFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn pred(self) -> u32 {
        ((self.0 >> 16) & 0x7) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn pred_inv(self) -> bool {
        (self.0 & 0x80000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn clamp(self) -> super::operand_enums::Clamp {
        super::operand_enums::Clamp::from(((self.0 >> 49) & 0x3) as u8)
    }
    #[inline(always)]
    #[must_use]
    pub fn dim(self) -> super::operand_enums::SuDim {
        super::operand_enums::SuDim::from(((self.0 >> 33) & 0x7) as u8)
    }
    #[inline(always)]
    #[must_use]
    pub fn cache_op(self) -> super::operand_enums::CacheOpSt {
        unsafe { core::mem::transmute(((self.0 >> 24) & 0x3) as u8) }
    }
    #[inline(always)]
    #[must_use]
    pub fn rgba(self) -> super::operand_enums::SuRgba {
        super::operand_enums::SuRgba::from(((self.0 >> 20) & 0xF) as u8)
    }
}

/// Decoded `InstSust` instruction.
#[derive(Clone, Copy)]
pub struct InstSust(u64);

impl InstSust {
    /// Creates a new decoder from a raw opcode word.
    #[inline(always)]
    #[must_use]
    pub const fn new(opcode: u64) -> Self {
        Self(opcode)
    }
    #[inline(always)]
    #[must_use]
    pub fn dest(self) -> u32 {
        (self.0 & 0xFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn src_a(self) -> u32 {
        ((self.0 >> 8) & 0xFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn pred(self) -> u32 {
        ((self.0 >> 16) & 0x7) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn pred_inv(self) -> bool {
        (self.0 & 0x80000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn clamp(self) -> super::operand_enums::Clamp {
        super::operand_enums::Clamp::from(((self.0 >> 49) & 0x3) as u8)
    }
    #[inline(always)]
    #[must_use]
    pub fn tid_b(self) -> u32 {
        ((self.0 >> 36) & 0x1FFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn dim(self) -> super::operand_enums::SuDim {
        super::operand_enums::SuDim::from(((self.0 >> 33) & 0x7) as u8)
    }
    #[inline(always)]
    #[must_use]
    pub fn cache_op(self) -> super::operand_enums::CacheOpSt {
        unsafe { core::mem::transmute(((self.0 >> 24) & 0x3) as u8) }
    }
    #[inline(always)]
    #[must_use]
    pub fn rgba(self) -> super::operand_enums::SuRgba {
        super::operand_enums::SuRgba::from(((self.0 >> 20) & 0xF) as u8)
    }
}

/// Decoded `InstSync` instruction.
#[derive(Clone, Copy)]
pub struct InstSync(u64);

impl InstSync {
    /// Creates a new decoder from a raw opcode word.
    #[inline(always)]
    #[must_use]
    pub const fn new(opcode: u64) -> Self {
        Self(opcode)
    }
    #[inline(always)]
    #[must_use]
    pub fn pred(self) -> u32 {
        ((self.0 >> 16) & 0x7) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn pred_inv(self) -> bool {
        (self.0 & 0x80000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn ccc(self) -> super::operand_enums::Ccc {
        unsafe { core::mem::transmute((self.0 & 0x1F) as u8) }
    }
}

/// Decoded `InstTex` instruction.
#[derive(Clone, Copy)]
pub struct InstTex(u64);

impl InstTex {
    /// Creates a new decoder from a raw opcode word.
    #[inline(always)]
    #[must_use]
    pub const fn new(opcode: u64) -> Self {
        Self(opcode)
    }
    #[inline(always)]
    #[must_use]
    pub fn dest(self) -> u32 {
        (self.0 & 0xFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn src_a(self) -> u32 {
        ((self.0 >> 8) & 0xFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn src_b(self) -> u32 {
        ((self.0 >> 20) & 0xFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn pred(self) -> u32 {
        ((self.0 >> 16) & 0x7) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn pred_inv(self) -> bool {
        (self.0 & 0x80000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn lc(self) -> bool {
        (self.0 & 0x400000000000000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn dest_pred(self) -> u32 {
        ((self.0 >> 51) & 0x7) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn tid_b(self) -> u32 {
        ((self.0 >> 36) & 0x1FFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn lod(self) -> super::operand_enums::Lod {
        super::operand_enums::Lod::from(((self.0 >> 55) & 0x7) as u8)
    }
    #[inline(always)]
    #[must_use]
    pub fn aoffi(self) -> bool {
        (self.0 & 0x40000000000000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn dc(self) -> bool {
        (self.0 & 0x4000000000000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn ndv(self) -> bool {
        (self.0 & 0x800000000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn dim(self) -> super::operand_enums::TexDim {
        unsafe { core::mem::transmute(((self.0 >> 28) & 0x7) as u8) }
    }
    #[inline(always)]
    #[must_use]
    pub fn w_mask(self) -> u32 {
        ((self.0 >> 31) & 0xF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn nodep(self) -> bool {
        (self.0 & 0x2000000000000) != 0
    }
}

/// Decoded `InstTexB` instruction.
#[derive(Clone, Copy)]
pub struct InstTexB(u64);

impl InstTexB {
    /// Creates a new decoder from a raw opcode word.
    #[inline(always)]
    #[must_use]
    pub const fn new(opcode: u64) -> Self {
        Self(opcode)
    }
    #[inline(always)]
    #[must_use]
    pub fn dest(self) -> u32 {
        (self.0 & 0xFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn src_a(self) -> u32 {
        ((self.0 >> 8) & 0xFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn src_b(self) -> u32 {
        ((self.0 >> 20) & 0xFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn pred(self) -> u32 {
        ((self.0 >> 16) & 0x7) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn pred_inv(self) -> bool {
        (self.0 & 0x80000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn lcb(self) -> bool {
        (self.0 & 0x10000000000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn dest_pred(self) -> u32 {
        ((self.0 >> 51) & 0x7) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn lodb(self) -> super::operand_enums::Lod {
        super::operand_enums::Lod::from(((self.0 >> 37) & 0x7) as u8)
    }
    #[inline(always)]
    #[must_use]
    pub fn aoffib(self) -> bool {
        (self.0 & 0x1000000000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn dc(self) -> bool {
        (self.0 & 0x4000000000000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn ndv(self) -> bool {
        (self.0 & 0x800000000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn dim(self) -> super::operand_enums::TexDim {
        unsafe { core::mem::transmute(((self.0 >> 28) & 0x7) as u8) }
    }
    #[inline(always)]
    #[must_use]
    pub fn w_mask(self) -> u32 {
        ((self.0 >> 31) & 0xF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn nodep(self) -> bool {
        (self.0 & 0x2000000000000) != 0
    }
}

/// Decoded `InstTexs` instruction.
#[derive(Clone, Copy)]
pub struct InstTexs(u64);

impl InstTexs {
    /// Creates a new decoder from a raw opcode word.
    #[inline(always)]
    #[must_use]
    pub const fn new(opcode: u64) -> Self {
        Self(opcode)
    }
    #[inline(always)]
    #[must_use]
    pub fn dest(self) -> u32 {
        (self.0 & 0xFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn src_a(self) -> u32 {
        ((self.0 >> 8) & 0xFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn src_b(self) -> u32 {
        ((self.0 >> 20) & 0xFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn pred(self) -> u32 {
        ((self.0 >> 16) & 0x7) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn pred_inv(self) -> bool {
        (self.0 & 0x80000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn tid_b(self) -> u32 {
        ((self.0 >> 36) & 0x1FFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn target(self) -> super::operand_enums::TexsTarget {
        super::operand_enums::TexsTarget::from(((self.0 >> 53) & 0xF) as u8)
    }
    #[inline(always)]
    #[must_use]
    pub fn w_mask(self) -> u32 {
        ((self.0 >> 50) & 0x7) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn nodep(self) -> bool {
        (self.0 & 0x2000000000000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn dest2(self) -> u32 {
        ((self.0 >> 28) & 0xFF) as u32
    }
}

/// Decoded `InstTld` instruction.
#[derive(Clone, Copy)]
pub struct InstTld(u64);

impl InstTld {
    /// Creates a new decoder from a raw opcode word.
    #[inline(always)]
    #[must_use]
    pub const fn new(opcode: u64) -> Self {
        Self(opcode)
    }
    #[inline(always)]
    #[must_use]
    pub fn dest(self) -> u32 {
        (self.0 & 0xFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn src_a(self) -> u32 {
        ((self.0 >> 8) & 0xFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn src_b(self) -> u32 {
        ((self.0 >> 20) & 0xFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn pred(self) -> u32 {
        ((self.0 >> 16) & 0x7) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn pred_inv(self) -> bool {
        (self.0 & 0x80000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn tid_b(self) -> u32 {
        ((self.0 >> 36) & 0x1FFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn w_mask(self) -> u32 {
        ((self.0 >> 31) & 0xF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn lod(self) -> bool {
        (self.0 & 0x80000000000000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn toff(self) -> bool {
        (self.0 & 0x800000000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn ms(self) -> bool {
        (self.0 & 0x4000000000000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn cl(self) -> bool {
        (self.0 & 0x40000000000000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn nodep(self) -> bool {
        (self.0 & 0x2000000000000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn dest_pred(self) -> u32 {
        ((self.0 >> 51) & 0x7) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn dim(self) -> super::operand_enums::TexDim {
        unsafe { core::mem::transmute(((self.0 >> 28) & 0x7) as u8) }
    }
}

/// Decoded `InstTldB` instruction.
#[derive(Clone, Copy)]
pub struct InstTldB(u64);

impl InstTldB {
    /// Creates a new decoder from a raw opcode word.
    #[inline(always)]
    #[must_use]
    pub const fn new(opcode: u64) -> Self {
        Self(opcode)
    }
    #[inline(always)]
    #[must_use]
    pub fn dest(self) -> u32 {
        (self.0 & 0xFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn src_a(self) -> u32 {
        ((self.0 >> 8) & 0xFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn src_b(self) -> u32 {
        ((self.0 >> 20) & 0xFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn pred(self) -> u32 {
        ((self.0 >> 16) & 0x7) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn pred_inv(self) -> bool {
        (self.0 & 0x80000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn w_mask(self) -> u32 {
        ((self.0 >> 31) & 0xF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn lod(self) -> bool {
        (self.0 & 0x80000000000000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn toff(self) -> bool {
        (self.0 & 0x800000000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn ms(self) -> bool {
        (self.0 & 0x4000000000000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn cl(self) -> bool {
        (self.0 & 0x40000000000000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn nodep(self) -> bool {
        (self.0 & 0x2000000000000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn dest_pred(self) -> u32 {
        ((self.0 >> 51) & 0x7) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn dim(self) -> super::operand_enums::TexDim {
        unsafe { core::mem::transmute(((self.0 >> 28) & 0x7) as u8) }
    }
}

/// Decoded `InstTlds` instruction.
#[derive(Clone, Copy)]
pub struct InstTlds(u64);

impl InstTlds {
    /// Creates a new decoder from a raw opcode word.
    #[inline(always)]
    #[must_use]
    pub const fn new(opcode: u64) -> Self {
        Self(opcode)
    }
    #[inline(always)]
    #[must_use]
    pub fn dest(self) -> u32 {
        (self.0 & 0xFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn src_a(self) -> u32 {
        ((self.0 >> 8) & 0xFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn src_b(self) -> u32 {
        ((self.0 >> 20) & 0xFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn pred(self) -> u32 {
        ((self.0 >> 16) & 0x7) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn pred_inv(self) -> bool {
        (self.0 & 0x80000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn tid_b(self) -> u32 {
        ((self.0 >> 36) & 0x1FFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn target(self) -> super::operand_enums::TldsTarget {
        super::operand_enums::TldsTarget::from(((self.0 >> 53) & 0xF) as u8)
    }
    #[inline(always)]
    #[must_use]
    pub fn w_mask(self) -> u32 {
        ((self.0 >> 50) & 0x7) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn nodep(self) -> bool {
        (self.0 & 0x2000000000000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn dest2(self) -> u32 {
        ((self.0 >> 28) & 0xFF) as u32
    }
}

/// Decoded `InstTld4` instruction.
#[derive(Clone, Copy)]
pub struct InstTld4(u64);

impl InstTld4 {
    /// Creates a new decoder from a raw opcode word.
    #[inline(always)]
    #[must_use]
    pub const fn new(opcode: u64) -> Self {
        Self(opcode)
    }
    #[inline(always)]
    #[must_use]
    pub fn dest(self) -> u32 {
        (self.0 & 0xFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn src_a(self) -> u32 {
        ((self.0 >> 8) & 0xFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn src_b(self) -> u32 {
        ((self.0 >> 20) & 0xFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn pred(self) -> u32 {
        ((self.0 >> 16) & 0x7) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn pred_inv(self) -> bool {
        (self.0 & 0x80000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn lc(self) -> bool {
        (self.0 & 0x400000000000000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn dest_pred(self) -> u32 {
        ((self.0 >> 51) & 0x7) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn tid_b(self) -> u32 {
        ((self.0 >> 36) & 0x1FFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn tex_comp(self) -> super::operand_enums::TexComp {
        unsafe { core::mem::transmute(((self.0 >> 56) & 0x3) as u8) }
    }
    #[inline(always)]
    #[must_use]
    pub fn toff(self) -> super::operand_enums::TexOffset {
        super::operand_enums::TexOffset::from(((self.0 >> 54) & 0x3) as u8)
    }
    #[inline(always)]
    #[must_use]
    pub fn dc(self) -> bool {
        (self.0 & 0x4000000000000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn ndv(self) -> bool {
        (self.0 & 0x800000000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn dim(self) -> super::operand_enums::TexDim {
        unsafe { core::mem::transmute(((self.0 >> 28) & 0x7) as u8) }
    }
    #[inline(always)]
    #[must_use]
    pub fn w_mask(self) -> u32 {
        ((self.0 >> 31) & 0xF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn nodep(self) -> bool {
        (self.0 & 0x2000000000000) != 0
    }
}

/// Decoded `InstTld4B` instruction.
#[derive(Clone, Copy)]
pub struct InstTld4B(u64);

impl InstTld4B {
    /// Creates a new decoder from a raw opcode word.
    #[inline(always)]
    #[must_use]
    pub const fn new(opcode: u64) -> Self {
        Self(opcode)
    }
    #[inline(always)]
    #[must_use]
    pub fn dest(self) -> u32 {
        (self.0 & 0xFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn src_a(self) -> u32 {
        ((self.0 >> 8) & 0xFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn src_b(self) -> u32 {
        ((self.0 >> 20) & 0xFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn pred(self) -> u32 {
        ((self.0 >> 16) & 0x7) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn pred_inv(self) -> bool {
        (self.0 & 0x80000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn lc(self) -> bool {
        (self.0 & 0x10000000000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn dest_pred(self) -> u32 {
        ((self.0 >> 51) & 0x7) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn tex_comp(self) -> super::operand_enums::TexComp {
        unsafe { core::mem::transmute(((self.0 >> 38) & 0x3) as u8) }
    }
    #[inline(always)]
    #[must_use]
    pub fn toff(self) -> super::operand_enums::TexOffset {
        super::operand_enums::TexOffset::from(((self.0 >> 36) & 0x3) as u8)
    }
    #[inline(always)]
    #[must_use]
    pub fn dc(self) -> bool {
        (self.0 & 0x4000000000000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn ndv(self) -> bool {
        (self.0 & 0x800000000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn dim(self) -> super::operand_enums::TexDim {
        unsafe { core::mem::transmute(((self.0 >> 28) & 0x7) as u8) }
    }
    #[inline(always)]
    #[must_use]
    pub fn w_mask(self) -> u32 {
        ((self.0 >> 31) & 0xF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn nodep(self) -> bool {
        (self.0 & 0x2000000000000) != 0
    }
}

/// Decoded `InstTld4s` instruction.
#[derive(Clone, Copy)]
pub struct InstTld4s(u64);

impl InstTld4s {
    /// Creates a new decoder from a raw opcode word.
    #[inline(always)]
    #[must_use]
    pub const fn new(opcode: u64) -> Self {
        Self(opcode)
    }
    #[inline(always)]
    #[must_use]
    pub fn dest(self) -> u32 {
        (self.0 & 0xFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn src_a(self) -> u32 {
        ((self.0 >> 8) & 0xFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn src_b(self) -> u32 {
        ((self.0 >> 20) & 0xFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn pred(self) -> u32 {
        ((self.0 >> 16) & 0x7) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn pred_inv(self) -> bool {
        (self.0 & 0x80000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn tid_b(self) -> u32 {
        ((self.0 >> 36) & 0x1FFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn tex_comp(self) -> super::operand_enums::TexComp {
        unsafe { core::mem::transmute(((self.0 >> 52) & 0x3) as u8) }
    }
    #[inline(always)]
    #[must_use]
    pub fn aoffi(self) -> bool {
        (self.0 & 0x8000000000000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn dc(self) -> bool {
        (self.0 & 0x4000000000000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn nodep(self) -> bool {
        (self.0 & 0x2000000000000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn dest2(self) -> u32 {
        ((self.0 >> 28) & 0xFF) as u32
    }
}

/// Decoded `InstTmml` instruction.
#[derive(Clone, Copy)]
pub struct InstTmml(u64);

impl InstTmml {
    /// Creates a new decoder from a raw opcode word.
    #[inline(always)]
    #[must_use]
    pub const fn new(opcode: u64) -> Self {
        Self(opcode)
    }
    #[inline(always)]
    #[must_use]
    pub fn dest(self) -> u32 {
        (self.0 & 0xFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn src_a(self) -> u32 {
        ((self.0 >> 8) & 0xFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn src_b(self) -> u32 {
        ((self.0 >> 20) & 0xFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn pred(self) -> u32 {
        ((self.0 >> 16) & 0x7) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn pred_inv(self) -> bool {
        (self.0 & 0x80000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn nodep(self) -> bool {
        (self.0 & 0x2000000000000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn tid_b(self) -> u32 {
        ((self.0 >> 36) & 0x1FFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn ndv(self) -> bool {
        (self.0 & 0x800000000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn w_mask(self) -> u32 {
        ((self.0 >> 31) & 0xF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn dim(self) -> super::operand_enums::TexDim {
        unsafe { core::mem::transmute(((self.0 >> 28) & 0x7) as u8) }
    }
}

/// Decoded `InstTmmlB` instruction.
#[derive(Clone, Copy)]
pub struct InstTmmlB(u64);

impl InstTmmlB {
    /// Creates a new decoder from a raw opcode word.
    #[inline(always)]
    #[must_use]
    pub const fn new(opcode: u64) -> Self {
        Self(opcode)
    }
    #[inline(always)]
    #[must_use]
    pub fn dest(self) -> u32 {
        (self.0 & 0xFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn src_a(self) -> u32 {
        ((self.0 >> 8) & 0xFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn src_b(self) -> u32 {
        ((self.0 >> 20) & 0xFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn pred(self) -> u32 {
        ((self.0 >> 16) & 0x7) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn pred_inv(self) -> bool {
        (self.0 & 0x80000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn nodep(self) -> bool {
        (self.0 & 0x2000000000000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn ndv(self) -> bool {
        (self.0 & 0x800000000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn w_mask(self) -> u32 {
        ((self.0 >> 31) & 0xF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn dim(self) -> super::operand_enums::TexDim {
        unsafe { core::mem::transmute(((self.0 >> 28) & 0x7) as u8) }
    }
}

/// Decoded `InstTxa` instruction.
#[derive(Clone, Copy)]
pub struct InstTxa(u64);

impl InstTxa {
    /// Creates a new decoder from a raw opcode word.
    #[inline(always)]
    #[must_use]
    pub const fn new(opcode: u64) -> Self {
        Self(opcode)
    }
    #[inline(always)]
    #[must_use]
    pub fn dest(self) -> u32 {
        (self.0 & 0xFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn src_a(self) -> u32 {
        ((self.0 >> 8) & 0xFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn pred(self) -> u32 {
        ((self.0 >> 16) & 0x7) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn pred_inv(self) -> bool {
        (self.0 & 0x80000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn nodep(self) -> bool {
        (self.0 & 0x2000000000000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn tid_b(self) -> u32 {
        ((self.0 >> 36) & 0x1FFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn ndv(self) -> bool {
        (self.0 & 0x800000000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn w_mask(self) -> u32 {
        ((self.0 >> 31) & 0xF) as u32
    }
}

/// Decoded `InstTxd` instruction.
#[derive(Clone, Copy)]
pub struct InstTxd(u64);

impl InstTxd {
    /// Creates a new decoder from a raw opcode word.
    #[inline(always)]
    #[must_use]
    pub const fn new(opcode: u64) -> Self {
        Self(opcode)
    }
    #[inline(always)]
    #[must_use]
    pub fn dest(self) -> u32 {
        (self.0 & 0xFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn src_a(self) -> u32 {
        ((self.0 >> 8) & 0xFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn src_b(self) -> u32 {
        ((self.0 >> 20) & 0xFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn pred(self) -> u32 {
        ((self.0 >> 16) & 0x7) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn pred_inv(self) -> bool {
        (self.0 & 0x80000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn dest_pred(self) -> u32 {
        ((self.0 >> 51) & 0x7) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn lc(self) -> bool {
        (self.0 & 0x4000000000000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn nodep(self) -> bool {
        (self.0 & 0x2000000000000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn tid_b(self) -> u32 {
        ((self.0 >> 36) & 0x1FFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn toff(self) -> bool {
        (self.0 & 0x800000000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn w_mask(self) -> u32 {
        ((self.0 >> 31) & 0xF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn dim(self) -> super::operand_enums::TexDim {
        unsafe { core::mem::transmute(((self.0 >> 28) & 0x7) as u8) }
    }
}

/// Decoded `InstTxdB` instruction.
#[derive(Clone, Copy)]
pub struct InstTxdB(u64);

impl InstTxdB {
    /// Creates a new decoder from a raw opcode word.
    #[inline(always)]
    #[must_use]
    pub const fn new(opcode: u64) -> Self {
        Self(opcode)
    }
    #[inline(always)]
    #[must_use]
    pub fn dest(self) -> u32 {
        (self.0 & 0xFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn src_a(self) -> u32 {
        ((self.0 >> 8) & 0xFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn src_b(self) -> u32 {
        ((self.0 >> 20) & 0xFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn pred(self) -> u32 {
        ((self.0 >> 16) & 0x7) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn pred_inv(self) -> bool {
        (self.0 & 0x80000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn dest_pred(self) -> u32 {
        ((self.0 >> 51) & 0x7) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn lc(self) -> bool {
        (self.0 & 0x4000000000000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn nodep(self) -> bool {
        (self.0 & 0x2000000000000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn toff(self) -> bool {
        (self.0 & 0x800000000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn w_mask(self) -> u32 {
        ((self.0 >> 31) & 0xF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn dim(self) -> super::operand_enums::TexDim {
        unsafe { core::mem::transmute(((self.0 >> 28) & 0x7) as u8) }
    }
}

/// Decoded `InstTxq` instruction.
#[derive(Clone, Copy)]
pub struct InstTxq(u64);

impl InstTxq {
    /// Creates a new decoder from a raw opcode word.
    #[inline(always)]
    #[must_use]
    pub const fn new(opcode: u64) -> Self {
        Self(opcode)
    }
    #[inline(always)]
    #[must_use]
    pub fn dest(self) -> u32 {
        (self.0 & 0xFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn src_a(self) -> u32 {
        ((self.0 >> 8) & 0xFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn pred(self) -> u32 {
        ((self.0 >> 16) & 0x7) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn pred_inv(self) -> bool {
        (self.0 & 0x80000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn nodep(self) -> bool {
        (self.0 & 0x2000000000000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn tid_b(self) -> u32 {
        ((self.0 >> 36) & 0x1FFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn w_mask(self) -> u32 {
        ((self.0 >> 31) & 0xF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn tex_query(self) -> super::operand_enums::TexQuery {
        super::operand_enums::TexQuery::from(((self.0 >> 22) & 0x3F) as u8)
    }
}

/// Decoded `InstTxqB` instruction.
#[derive(Clone, Copy)]
pub struct InstTxqB(u64);

impl InstTxqB {
    /// Creates a new decoder from a raw opcode word.
    #[inline(always)]
    #[must_use]
    pub const fn new(opcode: u64) -> Self {
        Self(opcode)
    }
    #[inline(always)]
    #[must_use]
    pub fn dest(self) -> u32 {
        (self.0 & 0xFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn src_a(self) -> u32 {
        ((self.0 >> 8) & 0xFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn pred(self) -> u32 {
        ((self.0 >> 16) & 0x7) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn pred_inv(self) -> bool {
        (self.0 & 0x80000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn nodep(self) -> bool {
        (self.0 & 0x2000000000000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn w_mask(self) -> u32 {
        ((self.0 >> 31) & 0xF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn tex_query(self) -> super::operand_enums::TexQuery {
        super::operand_enums::TexQuery::from(((self.0 >> 22) & 0x3F) as u8)
    }
}

/// Decoded `InstVabsdiff` instruction.
#[derive(Clone, Copy)]
pub struct InstVabsdiff(u64);

impl InstVabsdiff {
    /// Creates a new decoder from a raw opcode word.
    #[inline(always)]
    #[must_use]
    pub const fn new(opcode: u64) -> Self {
        Self(opcode)
    }
    #[inline(always)]
    #[must_use]
    pub fn dest(self) -> u32 {
        (self.0 & 0xFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn src_a(self) -> u32 {
        ((self.0 >> 8) & 0xFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn src_b(self) -> u32 {
        ((self.0 >> 20) & 0xFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn src_c(self) -> u32 {
        ((self.0 >> 39) & 0xFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn pred(self) -> u32 {
        ((self.0 >> 16) & 0x7) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn pred_inv(self) -> bool {
        (self.0 & 0x80000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn write_cc(self) -> bool {
        (self.0 & 0x800000000000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn d_format(self) -> bool {
        (self.0 & 0x40000000000000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn a_select(self) -> super::operand_enums::VectorSelect {
        super::operand_enums::VectorSelect::from(
            (((self.0 >> 45) & 0x8) | ((self.0 >> 36) & 0x7)) as u8,
        )
    }
    #[inline(always)]
    #[must_use]
    pub fn b_select(self) -> super::operand_enums::VectorSelect {
        super::operand_enums::VectorSelect::from(
            (((self.0 >> 46) & 0x8) | ((self.0 >> 28) & 0x7)) as u8,
        )
    }
    #[inline(always)]
    #[must_use]
    pub fn sat(self) -> bool {
        (self.0 & 0x80000000000000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn video_op(self) -> super::operand_enums::VideoOp {
        super::operand_enums::VideoOp::from(((self.0 >> 51) & 0x7) as u8)
    }
    #[inline(always)]
    #[must_use]
    pub fn b_video(self) -> bool {
        (self.0 & 0x4000000000000) != 0
    }
}

/// Decoded `InstVabsdiff4` instruction.
#[derive(Clone, Copy)]
pub struct InstVabsdiff4(u64);

impl InstVabsdiff4 {
    /// Creates a new decoder from a raw opcode word.
    #[inline(always)]
    #[must_use]
    pub const fn new(opcode: u64) -> Self {
        Self(opcode)
    }
    #[inline(always)]
    #[must_use]
    pub fn dest(self) -> u32 {
        (self.0 & 0xFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn src_a(self) -> u32 {
        ((self.0 >> 8) & 0xFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn src_b(self) -> u32 {
        ((self.0 >> 20) & 0xFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn src_c(self) -> u32 {
        ((self.0 >> 39) & 0xFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn pred(self) -> u32 {
        ((self.0 >> 16) & 0x7) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn pred_inv(self) -> bool {
        (self.0 & 0x80000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn write_cc(self) -> bool {
        (self.0 & 0x800000000000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn v_red(self) -> super::operand_enums::VideoRed {
        super::operand_enums::VideoRed::from(((self.0 >> 53) & 0x3) as u8)
    }
    #[inline(always)]
    #[must_use]
    pub fn lane_mask4(self) -> super::operand_enums::LaneMask4 {
        super::operand_enums::LaneMask4::from(
            (((self.0 >> 49) & 0xC) | ((self.0 >> 36) & 0x3)) as u8,
        )
    }
    #[inline(always)]
    #[must_use]
    pub fn sat(self) -> bool {
        (self.0 & 0x4000000000000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn src_b_fmt(self) -> bool {
        (self.0 & 0x2000000000000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn src_a_fmt(self) -> bool {
        (self.0 & 0x1000000000000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn d_format(self) -> bool {
        (self.0 & 0x4000000000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn asel4(self) -> super::operand_enums::ASelect4 {
        super::operand_enums::ASelect4::from(((self.0 >> 32) & 0xF) as u8)
    }
    #[inline(always)]
    #[must_use]
    pub fn bsel4(self) -> super::operand_enums::BSelect4 {
        super::operand_enums::BSelect4::from(((self.0 >> 28) & 0xF) as u8)
    }
}

/// Decoded `InstVadd` instruction.
#[derive(Clone, Copy)]
pub struct InstVadd(u64);

impl InstVadd {
    /// Creates a new decoder from a raw opcode word.
    #[inline(always)]
    #[must_use]
    pub const fn new(opcode: u64) -> Self {
        Self(opcode)
    }
    #[inline(always)]
    #[must_use]
    pub fn dest(self) -> u32 {
        (self.0 & 0xFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn src_a(self) -> u32 {
        ((self.0 >> 8) & 0xFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn src_b(self) -> u32 {
        ((self.0 >> 20) & 0xFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn src_c(self) -> u32 {
        ((self.0 >> 39) & 0xFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn pred(self) -> u32 {
        ((self.0 >> 16) & 0x7) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn pred_inv(self) -> bool {
        (self.0 & 0x80000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn imm16(self) -> u32 {
        ((self.0 >> 20) & 0xFFFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn write_cc(self) -> bool {
        (self.0 & 0x800000000000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn avg_mode(self) -> super::operand_enums::AvgMode {
        unsafe { core::mem::transmute(((self.0 >> 56) & 0x3) as u8) }
    }
    #[inline(always)]
    #[must_use]
    pub fn d_format(self) -> bool {
        (self.0 & 0x40000000000000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn a_select(self) -> super::operand_enums::VectorSelect {
        super::operand_enums::VectorSelect::from(
            (((self.0 >> 45) & 0x8) | ((self.0 >> 36) & 0x7)) as u8,
        )
    }
    #[inline(always)]
    #[must_use]
    pub fn b_select(self) -> super::operand_enums::VectorSelect {
        super::operand_enums::VectorSelect::from(
            (((self.0 >> 46) & 0x8) | ((self.0 >> 28) & 0x7)) as u8,
        )
    }
    #[inline(always)]
    #[must_use]
    pub fn sat(self) -> bool {
        (self.0 & 0x80000000000000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn video_op(self) -> super::operand_enums::VideoOp {
        super::operand_enums::VideoOp::from(((self.0 >> 51) & 0x7) as u8)
    }
    #[inline(always)]
    #[must_use]
    pub fn b_video(self) -> bool {
        (self.0 & 0x4000000000000) != 0
    }
}

/// Decoded `InstVmad` instruction.
#[derive(Clone, Copy)]
pub struct InstVmad(u64);

impl InstVmad {
    /// Creates a new decoder from a raw opcode word.
    #[inline(always)]
    #[must_use]
    pub const fn new(opcode: u64) -> Self {
        Self(opcode)
    }
    #[inline(always)]
    #[must_use]
    pub fn dest(self) -> u32 {
        (self.0 & 0xFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn src_a(self) -> u32 {
        ((self.0 >> 8) & 0xFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn src_b(self) -> u32 {
        ((self.0 >> 20) & 0xFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn src_c(self) -> u32 {
        ((self.0 >> 39) & 0xFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn pred(self) -> u32 {
        ((self.0 >> 16) & 0x7) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn pred_inv(self) -> bool {
        (self.0 & 0x80000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn imm16(self) -> u32 {
        ((self.0 >> 20) & 0xFFFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn write_cc(self) -> bool {
        (self.0 & 0x800000000000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn a_select(self) -> super::operand_enums::VectorSelect {
        super::operand_enums::VectorSelect::from(
            (((self.0 >> 45) & 0x8) | ((self.0 >> 36) & 0x7)) as u8,
        )
    }
    #[inline(always)]
    #[must_use]
    pub fn b_select(self) -> super::operand_enums::VectorSelect {
        super::operand_enums::VectorSelect::from(
            (((self.0 >> 46) & 0x8) | ((self.0 >> 28) & 0x7)) as u8,
        )
    }
    #[inline(always)]
    #[must_use]
    pub fn sat(self) -> bool {
        (self.0 & 0x80000000000000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn avg_mode(self) -> super::operand_enums::AvgMode {
        unsafe { core::mem::transmute(((self.0 >> 53) & 0x3) as u8) }
    }
    #[inline(always)]
    #[must_use]
    pub fn video_scale(self) -> super::operand_enums::VideoScale {
        super::operand_enums::VideoScale::from(((self.0 >> 51) & 0x3) as u8)
    }
    #[inline(always)]
    #[must_use]
    pub fn b_video(self) -> bool {
        (self.0 & 0x4000000000000) != 0
    }
}

/// Decoded `InstVmnmx` instruction.
#[derive(Clone, Copy)]
pub struct InstVmnmx(u64);

impl InstVmnmx {
    /// Creates a new decoder from a raw opcode word.
    #[inline(always)]
    #[must_use]
    pub const fn new(opcode: u64) -> Self {
        Self(opcode)
    }
    #[inline(always)]
    #[must_use]
    pub fn dest(self) -> u32 {
        (self.0 & 0xFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn src_a(self) -> u32 {
        ((self.0 >> 8) & 0xFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn src_b(self) -> u32 {
        ((self.0 >> 20) & 0xFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn src_c(self) -> u32 {
        ((self.0 >> 39) & 0xFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn pred(self) -> u32 {
        ((self.0 >> 16) & 0x7) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn pred_inv(self) -> bool {
        (self.0 & 0x80000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn imm16(self) -> u32 {
        ((self.0 >> 20) & 0xFFFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn write_cc(self) -> bool {
        (self.0 & 0x800000000000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn d_format(self) -> bool {
        (self.0 & 0x40000000000000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn a_select(self) -> super::operand_enums::VectorSelect {
        super::operand_enums::VectorSelect::from(
            (((self.0 >> 45) & 0x8) | ((self.0 >> 36) & 0x7)) as u8,
        )
    }
    #[inline(always)]
    #[must_use]
    pub fn b_select(self) -> super::operand_enums::VectorSelect {
        super::operand_enums::VectorSelect::from(
            (((self.0 >> 46) & 0x8) | ((self.0 >> 28) & 0x7)) as u8,
        )
    }
    #[inline(always)]
    #[must_use]
    pub fn sat(self) -> bool {
        (self.0 & 0x80000000000000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn video_op(self) -> super::operand_enums::VideoOp {
        super::operand_enums::VideoOp::from(((self.0 >> 51) & 0x7) as u8)
    }
    #[inline(always)]
    #[must_use]
    pub fn mn(self) -> bool {
        (self.0 & 0x100000000000000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn b_video(self) -> bool {
        (self.0 & 0x4000000000000) != 0
    }
}

/// Decoded `InstVote` instruction.
#[derive(Clone, Copy)]
pub struct InstVote(u64);

impl InstVote {
    /// Creates a new decoder from a raw opcode word.
    #[inline(always)]
    #[must_use]
    pub const fn new(opcode: u64) -> Self {
        Self(opcode)
    }
    #[inline(always)]
    #[must_use]
    pub fn dest(self) -> u32 {
        (self.0 & 0xFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn pred(self) -> u32 {
        ((self.0 >> 16) & 0x7) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn pred_inv(self) -> bool {
        (self.0 & 0x80000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn src_pred(self) -> u32 {
        ((self.0 >> 39) & 0x7) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn src_pred_inv(self) -> bool {
        (self.0 & 0x40000000000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn vote_mode(self) -> super::operand_enums::VoteMode {
        super::operand_enums::VoteMode::from(((self.0 >> 48) & 0x3) as u8)
    }
    #[inline(always)]
    #[must_use]
    pub fn vp_dest(self) -> u32 {
        ((self.0 >> 45) & 0x7) as u32
    }
}

/// Decoded `InstVotevtg` instruction.
#[derive(Clone, Copy)]
pub struct InstVotevtg(u64);

impl InstVotevtg {
    /// Creates a new decoder from a raw opcode word.
    #[inline(always)]
    #[must_use]
    pub const fn new(opcode: u64) -> Self {
        Self(opcode)
    }
    #[inline(always)]
    #[must_use]
    pub fn pred(self) -> u32 {
        ((self.0 >> 16) & 0x7) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn pred_inv(self) -> bool {
        (self.0 & 0x80000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn vote_mode(self) -> super::operand_enums::VoteMode {
        super::operand_enums::VoteMode::from(((self.0 >> 48) & 0x3) as u8)
    }
    #[inline(always)]
    #[must_use]
    pub fn imm28(self) -> u32 {
        ((self.0 >> 20) & 0xFFFFFFF) as u32
    }
}

/// Decoded `InstVset` instruction.
#[derive(Clone, Copy)]
pub struct InstVset(u64);

impl InstVset {
    /// Creates a new decoder from a raw opcode word.
    #[inline(always)]
    #[must_use]
    pub const fn new(opcode: u64) -> Self {
        Self(opcode)
    }
    #[inline(always)]
    #[must_use]
    pub fn dest(self) -> u32 {
        (self.0 & 0xFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn src_a(self) -> u32 {
        ((self.0 >> 8) & 0xFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn src_b(self) -> u32 {
        ((self.0 >> 20) & 0xFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn src_c(self) -> u32 {
        ((self.0 >> 39) & 0xFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn pred(self) -> u32 {
        ((self.0 >> 16) & 0x7) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn pred_inv(self) -> bool {
        (self.0 & 0x80000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn write_cc(self) -> bool {
        (self.0 & 0x800000000000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn v_comp(self) -> super::operand_enums::IComp {
        unsafe { core::mem::transmute(((self.0 >> 54) & 0x7) as u8) }
    }
    #[inline(always)]
    #[must_use]
    pub fn a_select(self) -> super::operand_enums::VectorSelect {
        super::operand_enums::VectorSelect::from(
            (((self.0 >> 45) & 0x8) | ((self.0 >> 36) & 0x7)) as u8,
        )
    }
    #[inline(always)]
    #[must_use]
    pub fn b_select(self) -> super::operand_enums::VectorSelect {
        super::operand_enums::VectorSelect::from(
            (((self.0 >> 46) & 0x8) | ((self.0 >> 28) & 0x7)) as u8,
        )
    }
    #[inline(always)]
    #[must_use]
    pub fn video_op(self) -> super::operand_enums::VideoOp {
        super::operand_enums::VideoOp::from(((self.0 >> 51) & 0x7) as u8)
    }
    #[inline(always)]
    #[must_use]
    pub fn b_video(self) -> bool {
        (self.0 & 0x4000000000000) != 0
    }
}

/// Decoded `InstVsetp` instruction.
#[derive(Clone, Copy)]
pub struct InstVsetp(u64);

impl InstVsetp {
    /// Creates a new decoder from a raw opcode word.
    #[inline(always)]
    #[must_use]
    pub const fn new(opcode: u64) -> Self {
        Self(opcode)
    }
    #[inline(always)]
    #[must_use]
    pub fn src_a(self) -> u32 {
        ((self.0 >> 8) & 0xFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn src_b(self) -> u32 {
        ((self.0 >> 20) & 0xFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn pred(self) -> u32 {
        ((self.0 >> 16) & 0x7) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn pred_inv(self) -> bool {
        (self.0 & 0x80000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn imm16(self) -> u32 {
        ((self.0 >> 20) & 0xFFFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn a_select(self) -> super::operand_enums::VectorSelect {
        super::operand_enums::VectorSelect::from(
            (((self.0 >> 45) & 0x8) | ((self.0 >> 36) & 0x7)) as u8,
        )
    }
    #[inline(always)]
    #[must_use]
    pub fn b_select(self) -> super::operand_enums::VectorSelect {
        super::operand_enums::VectorSelect::from(
            (((self.0 >> 46) & 0x8) | ((self.0 >> 28) & 0x7)) as u8,
        )
    }
    #[inline(always)]
    #[must_use]
    pub fn v_comp(self) -> super::operand_enums::IComp {
        unsafe { core::mem::transmute((((self.0 >> 45) & 0x4) | ((self.0 >> 43) & 0x3)) as u8) }
    }
    #[inline(always)]
    #[must_use]
    pub fn bool_op(self) -> super::operand_enums::BoolOp {
        super::operand_enums::BoolOp::from(((self.0 >> 45) & 0x3) as u8)
    }
    #[inline(always)]
    #[must_use]
    pub fn src_pred(self) -> u32 {
        ((self.0 >> 39) & 0x7) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn src_pred_inv(self) -> bool {
        (self.0 & 0x40000000000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn dest_pred(self) -> u32 {
        ((self.0 >> 3) & 0x7) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn dest_pred_inv(self) -> u32 {
        (self.0 & 0x7) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn b_video(self) -> bool {
        (self.0 & 0x4000000000000) != 0
    }
}

/// Decoded `InstVshl` instruction.
#[derive(Clone, Copy)]
pub struct InstVshl(u64);

impl InstVshl {
    /// Creates a new decoder from a raw opcode word.
    #[inline(always)]
    #[must_use]
    pub const fn new(opcode: u64) -> Self {
        Self(opcode)
    }
    #[inline(always)]
    #[must_use]
    pub fn dest(self) -> u32 {
        (self.0 & 0xFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn src_a(self) -> u32 {
        ((self.0 >> 8) & 0xFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn src_b(self) -> u32 {
        ((self.0 >> 20) & 0xFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn src_c(self) -> u32 {
        ((self.0 >> 39) & 0xFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn pred(self) -> u32 {
        ((self.0 >> 16) & 0x7) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn pred_inv(self) -> bool {
        (self.0 & 0x80000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn write_cc(self) -> bool {
        (self.0 & 0x800000000000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn mv(self) -> bool {
        (self.0 & 0x2000000000000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn d_format(self) -> bool {
        (self.0 & 0x40000000000000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn a_select(self) -> super::operand_enums::VectorSelect {
        super::operand_enums::VectorSelect::from(
            (((self.0 >> 45) & 0x8) | ((self.0 >> 36) & 0x7)) as u8,
        )
    }
    #[inline(always)]
    #[must_use]
    pub fn b_select(self) -> super::operand_enums::VectorSelect {
        super::operand_enums::VectorSelect::from(((self.0 >> 28) & 0x7) as u8)
    }
    #[inline(always)]
    #[must_use]
    pub fn sat(self) -> bool {
        (self.0 & 0x80000000000000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn video_op(self) -> super::operand_enums::VideoOp {
        super::operand_enums::VideoOp::from(((self.0 >> 51) & 0x7) as u8)
    }
    #[inline(always)]
    #[must_use]
    pub fn b_video(self) -> bool {
        (self.0 & 0x4000000000000) != 0
    }
}

/// Decoded `InstVshr` instruction.
#[derive(Clone, Copy)]
pub struct InstVshr(u64);

impl InstVshr {
    /// Creates a new decoder from a raw opcode word.
    #[inline(always)]
    #[must_use]
    pub const fn new(opcode: u64) -> Self {
        Self(opcode)
    }
    #[inline(always)]
    #[must_use]
    pub fn dest(self) -> u32 {
        (self.0 & 0xFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn src_a(self) -> u32 {
        ((self.0 >> 8) & 0xFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn src_b(self) -> u32 {
        ((self.0 >> 20) & 0xFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn src_c(self) -> u32 {
        ((self.0 >> 39) & 0xFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn pred(self) -> u32 {
        ((self.0 >> 16) & 0x7) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn pred_inv(self) -> bool {
        (self.0 & 0x80000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn write_cc(self) -> bool {
        (self.0 & 0x800000000000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn mv(self) -> bool {
        (self.0 & 0x2000000000000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn d_format(self) -> bool {
        (self.0 & 0x40000000000000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn a_select(self) -> super::operand_enums::VectorSelect {
        super::operand_enums::VectorSelect::from(
            (((self.0 >> 45) & 0x8) | ((self.0 >> 36) & 0x7)) as u8,
        )
    }
    #[inline(always)]
    #[must_use]
    pub fn b_select(self) -> super::operand_enums::VectorSelect {
        super::operand_enums::VectorSelect::from(((self.0 >> 28) & 0x7) as u8)
    }
    #[inline(always)]
    #[must_use]
    pub fn sat(self) -> bool {
        (self.0 & 0x80000000000000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn video_op(self) -> super::operand_enums::VideoOp {
        super::operand_enums::VideoOp::from(((self.0 >> 51) & 0x7) as u8)
    }
    #[inline(always)]
    #[must_use]
    pub fn b_video(self) -> bool {
        (self.0 & 0x4000000000000) != 0
    }
}

/// Decoded `InstXmadR` instruction.
#[derive(Clone, Copy)]
pub struct InstXmadR(u64);

impl InstXmadR {
    /// Creates a new decoder from a raw opcode word.
    #[inline(always)]
    #[must_use]
    pub const fn new(opcode: u64) -> Self {
        Self(opcode)
    }
    #[inline(always)]
    #[must_use]
    pub fn dest(self) -> u32 {
        (self.0 & 0xFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn src_a(self) -> u32 {
        ((self.0 >> 8) & 0xFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn src_b(self) -> u32 {
        ((self.0 >> 20) & 0xFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn src_c(self) -> u32 {
        ((self.0 >> 39) & 0xFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn pred(self) -> u32 {
        ((self.0 >> 16) & 0x7) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn pred_inv(self) -> bool {
        (self.0 & 0x80000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn write_cc(self) -> bool {
        (self.0 & 0x800000000000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn hilo_a(self) -> bool {
        (self.0 & 0x20000000000000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn xmad_cop(self) -> super::operand_enums::XmadCop {
        super::operand_enums::XmadCop::from(((self.0 >> 50) & 0x7) as u8)
    }
    #[inline(always)]
    #[must_use]
    pub fn b_signed(self) -> bool {
        (self.0 & 0x2000000000000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn a_signed(self) -> bool {
        (self.0 & 0x1000000000000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn x(self) -> bool {
        (self.0 & 0x4000000000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn mrg(self) -> bool {
        (self.0 & 0x2000000000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn psl(self) -> bool {
        (self.0 & 0x1000000000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn hilo_b(self) -> bool {
        (self.0 & 0x800000000) != 0
    }
}

/// Decoded `InstXmadI` instruction.
#[derive(Clone, Copy)]
pub struct InstXmadI(u64);

impl InstXmadI {
    /// Creates a new decoder from a raw opcode word.
    #[inline(always)]
    #[must_use]
    pub const fn new(opcode: u64) -> Self {
        Self(opcode)
    }
    #[inline(always)]
    #[must_use]
    pub fn dest(self) -> u32 {
        (self.0 & 0xFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn src_a(self) -> u32 {
        ((self.0 >> 8) & 0xFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn src_c(self) -> u32 {
        ((self.0 >> 39) & 0xFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn pred(self) -> u32 {
        ((self.0 >> 16) & 0x7) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn pred_inv(self) -> bool {
        (self.0 & 0x80000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn write_cc(self) -> bool {
        (self.0 & 0x800000000000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn imm16(self) -> u32 {
        ((self.0 >> 20) & 0xFFFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn hilo_a(self) -> bool {
        (self.0 & 0x20000000000000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn xmad_cop(self) -> super::operand_enums::XmadCop {
        super::operand_enums::XmadCop::from(((self.0 >> 50) & 0x7) as u8)
    }
    #[inline(always)]
    #[must_use]
    pub fn b_signed(self) -> bool {
        (self.0 & 0x2000000000000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn a_signed(self) -> bool {
        (self.0 & 0x1000000000000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn x(self) -> bool {
        (self.0 & 0x4000000000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn mrg(self) -> bool {
        (self.0 & 0x2000000000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn psl(self) -> bool {
        (self.0 & 0x1000000000) != 0
    }
}

/// Decoded `InstXmadC` instruction.
#[derive(Clone, Copy)]
pub struct InstXmadC(u64);

impl InstXmadC {
    /// Creates a new decoder from a raw opcode word.
    #[inline(always)]
    #[must_use]
    pub const fn new(opcode: u64) -> Self {
        Self(opcode)
    }
    #[inline(always)]
    #[must_use]
    pub fn dest(self) -> u32 {
        (self.0 & 0xFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn src_a(self) -> u32 {
        ((self.0 >> 8) & 0xFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn cbuf_slot(self) -> u32 {
        ((self.0 >> 34) & 0x1F) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn cbuf_offset(self) -> u32 {
        ((self.0 >> 20) & 0x3FFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn src_c(self) -> u32 {
        ((self.0 >> 39) & 0xFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn pred(self) -> u32 {
        ((self.0 >> 16) & 0x7) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn pred_inv(self) -> bool {
        (self.0 & 0x80000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn write_cc(self) -> bool {
        (self.0 & 0x800000000000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn mrg(self) -> bool {
        (self.0 & 0x100000000000000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn psl(self) -> bool {
        (self.0 & 0x80000000000000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn x(self) -> bool {
        (self.0 & 0x40000000000000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn hilo_a(self) -> bool {
        (self.0 & 0x20000000000000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn hilo_b(self) -> bool {
        (self.0 & 0x10000000000000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn xmad_cop(self) -> super::operand_enums::XmadCop2 {
        unsafe { core::mem::transmute(((self.0 >> 50) & 0x3) as u8) }
    }
    #[inline(always)]
    #[must_use]
    pub fn b_signed(self) -> bool {
        (self.0 & 0x2000000000000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn a_signed(self) -> bool {
        (self.0 & 0x1000000000000) != 0
    }
}

/// Decoded `InstXmadRc` instruction.
#[derive(Clone, Copy)]
pub struct InstXmadRc(u64);

impl InstXmadRc {
    /// Creates a new decoder from a raw opcode word.
    #[inline(always)]
    #[must_use]
    pub const fn new(opcode: u64) -> Self {
        Self(opcode)
    }
    #[inline(always)]
    #[must_use]
    pub fn dest(self) -> u32 {
        (self.0 & 0xFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn src_a(self) -> u32 {
        ((self.0 >> 8) & 0xFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn src_c(self) -> u32 {
        ((self.0 >> 39) & 0xFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn cbuf_slot(self) -> u32 {
        ((self.0 >> 34) & 0x1F) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn cbuf_offset(self) -> u32 {
        ((self.0 >> 20) & 0x3FFF) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn pred(self) -> u32 {
        ((self.0 >> 16) & 0x7) as u32
    }
    #[inline(always)]
    #[must_use]
    pub fn pred_inv(self) -> bool {
        (self.0 & 0x80000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn write_cc(self) -> bool {
        (self.0 & 0x800000000000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn x(self) -> bool {
        (self.0 & 0x40000000000000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn hilo_a(self) -> bool {
        (self.0 & 0x20000000000000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn hilo_b(self) -> bool {
        (self.0 & 0x10000000000000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn xmad_cop(self) -> super::operand_enums::XmadCop2 {
        unsafe { core::mem::transmute(((self.0 >> 50) & 0x3) as u8) }
    }
    #[inline(always)]
    #[must_use]
    pub fn b_signed(self) -> bool {
        (self.0 & 0x2000000000000) != 0
    }
    #[inline(always)]
    #[must_use]
    pub fn a_signed(self) -> bool {
        (self.0 & 0x1000000000000) != 0
    }
}

// Total structs generated: 292
