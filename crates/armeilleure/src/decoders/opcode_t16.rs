// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! Thumb-1 (T16) instruction opcode types.
//!
//! These types decode 16-bit Thumb mode instructions. Each struct corresponds
//! to a C# `OpCodeT16*` class. T16 instructions always set `Cond = Al` and
//! `is_thumb = true`, with the instruction size being 2 bytes.

// Bit manipulation on instruction words inherently requires wrapping casts.
#![allow(clippy::cast_possible_wrap)]
#![allow(clippy::cast_sign_loss)]
#![allow(clippy::cast_possible_truncation)]
#![allow(clippy::similar_names)]
#![allow(clippy::struct_excessive_bools)]
#![allow(clippy::unused_self)] // Constant-returning methods match C# interface properties.
#![allow(missing_docs)] // Fields mirror C# property names; self-documenting.

use super::condition::Condition;
use super::inst_name::InstName;
use super::opcode32::OpCode32Base;
use super::shift_type::ShiftType;

/// PC register alias for ARM32.
const PC_REG: u32 = 15;
/// SP register alias for ARM32.
const SP_REG: u32 = 13;

// ---------------------------------------------------------------------------
// Base helper
// ---------------------------------------------------------------------------

/// Create a T16 base opcode (Thumb mode, Cond = Al, 2-byte instruction).
const fn base_t16(inst_name: InstName, address: u64, op_code: u32) -> OpCode32Base {
    OpCode32Base {
        address,
        raw_op_code: op_code,
        inst_name,
        cond: Condition::Al,
        is_thumb: true,
    }
}

// ---------------------------------------------------------------------------
// Factory type alias
// ---------------------------------------------------------------------------

/// Factory function signature for constructing a T16 opcode from raw fields.
pub type MakeOpT16 = fn(InstName, u64, u32) -> OpCodeT16;

// ---------------------------------------------------------------------------
// T16 OpCode enum
// ---------------------------------------------------------------------------

/// Decoded Thumb-1 (16-bit) instruction.
#[derive(Debug, Clone, Copy)]
pub enum OpCodeT16 {
    /// Undefined / unrecognized.
    Undefined(OpCode32Base),
    /// Base (no extra fields -- used for NOP/Hint).
    Base(OpCode32Base),
    /// Add/sub with 3-bit immediate.
    AddSubImm3(OpCodeT16AddSubImm3),
    /// Add/sub with register operand.
    AddSubReg(OpCodeT16AddSubReg),
    /// Add/sub SP with 7-bit immediate.
    AddSubSp(OpCodeT16AddSubSp),
    /// ADR (PC-relative address).
    Adr(OpCodeT16Adr),
    /// ALU with 8-bit immediate.
    AluImm8(OpCodeT16AluImm8),
    /// ALU with zero immediate.
    AluImmZero(OpCodeT16AluImmZero),
    /// ALU register (high registers).
    AluRegHigh(OpCodeT16AluRegHigh),
    /// ALU register (low registers).
    AluRegLow(OpCodeT16AluRegLow),
    /// Extend (UXTB/SXTB/UXTH/SXTH).
    AluUx(OpCodeT16AluUx),
    /// Conditional branch with 8-bit immediate.
    BImm8(OpCodeT16BImm8),
    /// Unconditional branch with 11-bit immediate.
    BImm11(OpCodeT16BImm11),
    /// Compare-and-branch (CBZ/CBNZ).
    BImmCmp(OpCodeT16BImmCmp),
    /// Branch to register (BX/BLX).
    BReg(OpCodeT16BReg),
    /// Exception (SVC/BKPT).
    Exception(OpCodeT16Exception),
    /// If-Then block.
    IfThen(OpCodeT16IfThen),
    /// Memory with 5-bit immediate offset.
    MemImm5(OpCodeT16MemImm5),
    /// Memory literal (PC-relative load).
    MemLit(OpCodeT16MemLit),
    /// Load/store multiple.
    MemMult(OpCodeT16MemMult),
    /// Memory with register offset.
    MemReg(OpCodeT16MemReg),
    /// Memory SP-relative.
    MemSp(OpCodeT16MemSp),
    /// Stack push/pop.
    MemStack(OpCodeT16MemStack),
    /// Shift by immediate.
    ShiftImm(OpCodeT16ShiftImm),
    /// Shift by register.
    ShiftReg(OpCodeT16ShiftReg),
    /// SP-relative add (Rd = SP + imm).
    SpRel(OpCodeT16SpRel),
}

impl OpCodeT16 {
    /// Instruction name.
    #[must_use]
    pub const fn inst_name(&self) -> InstName {
        self.base().inst_name
    }

    /// Create a base instruction with no extra fields (NOP/Hint etc.).
    #[must_use]
    pub const fn create(inst_name: InstName, address: u64, op_code: u32) -> Self {
        Self::Base(base_t16(inst_name, address, op_code))
    }

    /// Create an undefined instruction.
    #[must_use]
    pub const fn undefined(address: u64, op_code: u32) -> Self {
        Self::Undefined(OpCode32Base {
            address,
            raw_op_code: op_code,
            inst_name: InstName::Und,
            cond: Condition::Al,
            is_thumb: true,
        })
    }

    /// Get the common base fields from any T16 variant.
    #[must_use]
    pub const fn base(&self) -> &OpCode32Base {
        match self {
            Self::Undefined(b) | Self::Base(b) => b,
            Self::AddSubImm3(v) => &v.base,
            Self::AddSubReg(v) => &v.base,
            Self::AddSubSp(v) => &v.base,
            Self::Adr(v) => &v.base,
            Self::AluImm8(v) => &v.base,
            Self::AluImmZero(v) => &v.base,
            Self::AluRegHigh(v) => &v.base,
            Self::AluRegLow(v) => &v.base,
            Self::AluUx(v) => &v.base,
            Self::BImm8(v) => &v.base,
            Self::BImm11(v) => &v.base,
            Self::BImmCmp(v) => &v.base,
            Self::BReg(v) => &v.base,
            Self::Exception(v) => &v.base,
            Self::IfThen(v) => &v.base,
            Self::MemImm5(v) => &v.base,
            Self::MemLit(v) => &v.base,
            Self::MemMult(v) => &v.base,
            Self::MemReg(v) => &v.base,
            Self::MemSp(v) => &v.base,
            Self::MemStack(v) => &v.base,
            Self::ShiftImm(v) => &v.base,
            Self::ShiftReg(v) => &v.base,
            Self::SpRel(v) => &v.base,
        }
    }

    /// Return explicit `set_flags` if fixed, or `None` when controlled by IT block.
    #[must_use]
    pub const fn set_flags(&self) -> Option<bool> {
        match self {
            Self::AddSubImm3(v) => v.set_flags,
            Self::AddSubReg(v) => v.set_flags,
            Self::AddSubSp(v) => Some(v.set_flags()),
            Self::AluImm8(v) => v.set_flags,
            Self::AluImmZero(v) => v.set_flags,
            Self::AluRegHigh(v) => v.set_flags,
            Self::AluRegLow(v) => v.set_flags,
            Self::AluUx(v) => Some(v.set_flags()),
            Self::ShiftImm(v) => v.set_flags,
            Self::ShiftReg(v) => v.set_flags,
            Self::SpRel(v) => Some(v.set_flags()),
            _ => None,
        }
    }

    /// Return the `rn` source register if this is a T16 ALU-class opcode.
    #[must_use]
    pub const fn alu_rn(&self) -> Option<u32> {
        match self {
            Self::AddSubImm3(v) => Some(v.rn),
            Self::AddSubReg(v) => Some(v.rn),
            Self::AddSubSp(v) => Some(v.rn()),
            Self::AluImm8(v) => Some(v.rn),
            Self::AluImmZero(v) => Some(v.rn),
            Self::AluRegHigh(v) => Some(v.rn),
            Self::AluRegLow(v) => Some(v.rn),
            Self::AluUx(v) => Some(v.rn()),
            Self::ShiftImm(v) => Some(v.rn()),
            Self::ShiftReg(v) => Some(v.rn),
            Self::SpRel(v) => Some(v.rn()),
            _ => None,
        }
    }

    /// Return the `rd` destination register if this is a T16 ALU-class opcode.
    #[must_use]
    pub const fn alu_rd(&self) -> Option<u32> {
        match self {
            Self::AddSubImm3(v) => Some(v.rd),
            Self::AddSubReg(v) => Some(v.rd),
            Self::AddSubSp(v) => Some(v.rd()),
            Self::Adr(v) => Some(v.rd),
            Self::AluImm8(v) => Some(v.rd),
            Self::AluImmZero(v) => Some(v.rd),
            Self::AluRegHigh(v) => Some(v.rd),
            Self::AluRegLow(v) => Some(v.rd),
            Self::AluUx(v) => Some(v.rd),
            Self::ShiftImm(v) => Some(v.rd),
            Self::ShiftReg(v) => Some(v.rd),
            Self::SpRel(v) => Some(v.rd),
            _ => None,
        }
    }

    /// Static target address if this is a direct branch immediate (`B`/`CBZ`/`CBNZ`).
    #[must_use]
    pub const fn direct_branch_target(&self) -> Option<u64> {
        match self {
            Self::BImm8(v) => Some(v.immediate as u64),
            Self::BImm11(v) => Some(v.immediate as u64),
            Self::BImmCmp(v) => Some(v.immediate as u64),
            _ => None,
        }
    }

    /// Number of predicated instructions started by an `IT` instruction (0 otherwise).
    #[must_use]
    pub const fn it_block_size(&self) -> u8 {
        match self {
            Self::IfThen(v) => v.if_then_block_size,
            _ => 0,
        }
    }

    /// Whether this T16 instruction can transfer control flow. Mirrors C# `Decoder.IsAarch32Branch`.
    #[must_use]
    pub const fn is_branch(&self) -> bool {
        if matches!(
            self,
            Self::BImm8(_) | Self::BImm11(_) | Self::BImmCmp(_) | Self::BReg(_)
        ) {
            return true;
        }
        if let Some(rd) = self.alu_rd() {
            if rd == PC_REG
                && !matches!(
                    self.inst_name(),
                    InstName::Tst | InstName::Teq | InstName::Cmp | InstName::Cmn
                )
            {
                return true;
            }
        }
        match self {
            Self::MemStack(v) => v.is_load && (v.register_mask & (1 << PC_REG)) != 0,
            Self::MemMult(v) => v.is_load && (v.register_mask & (1 << PC_REG)) != 0,
            _ => false,
        }
    }

    /// Whether this T16 instruction is an unconditional control transfer.
    #[must_use]
    pub const fn is_unconditional_branch(&self) -> bool {
        if matches!(self.inst_name(), InstName::Cbz | InstName::Cbnz) {
            return false;
        }
        self.is_branch() && matches!(self.base().cond, Condition::Al | Condition::Nv)
    }
}

// ---------------------------------------------------------------------------
// AddSubImm3
// ---------------------------------------------------------------------------

/// Add/sub with 3-bit immediate (ADD Rd, Rn, #imm3 / SUB Rd, Rn, #imm3).
#[derive(Debug, Clone, Copy)]
pub struct OpCodeT16AddSubImm3 {
    pub base: OpCode32Base,
    pub rd: u32,
    pub rn: u32,
    pub immediate: u32,
    pub is_rotated: bool,
    pub set_flags: Option<bool>,
}

impl OpCodeT16AddSubImm3 {
    /// Create as `OpCodeT16::AddSubImm3`.
    #[must_use]
    pub const fn create(inst_name: InstName, address: u64, op_code: u32) -> OpCodeT16 {
        OpCodeT16::AddSubImm3(Self {
            base: base_t16(inst_name, address, op_code),
            rd: op_code & 0x7,
            rn: (op_code >> 3) & 0x7,
            immediate: (op_code >> 6) & 0x7,
            is_rotated: false,
            set_flags: None,
        })
    }
}

// ---------------------------------------------------------------------------
// AddSubReg
// ---------------------------------------------------------------------------

/// Add/sub with register (ADD Rd, Rn, Rm / SUB Rd, Rn, Rm).
#[derive(Debug, Clone, Copy)]
pub struct OpCodeT16AddSubReg {
    pub base: OpCode32Base,
    pub rd: u32,
    pub rn: u32,
    pub rm: u32,
    pub set_flags: Option<bool>,
}

impl OpCodeT16AddSubReg {
    /// Create as `OpCodeT16::AddSubReg`.
    #[must_use]
    pub const fn create(inst_name: InstName, address: u64, op_code: u32) -> OpCodeT16 {
        OpCodeT16::AddSubReg(Self {
            base: base_t16(inst_name, address, op_code),
            rd: op_code & 0x7,
            rn: (op_code >> 3) & 0x7,
            rm: (op_code >> 6) & 0x7,
            set_flags: None,
        })
    }
}

// ---------------------------------------------------------------------------
// AddSubSp
// ---------------------------------------------------------------------------

/// Add/sub SP with 7-bit immediate (ADD SP, SP, #imm / SUB SP, SP, #imm).
#[derive(Debug, Clone, Copy)]
pub struct OpCodeT16AddSubSp {
    pub base: OpCode32Base,
    pub immediate: u32,
}

impl OpCodeT16AddSubSp {
    /// Destination register (always SP).
    #[must_use]
    pub const fn rd(&self) -> u32 {
        SP_REG
    }

    /// Source register (always SP).
    #[must_use]
    pub const fn rn(&self) -> u32 {
        SP_REG
    }

    /// `SetFlags` (always false).
    #[must_use]
    pub const fn set_flags(&self) -> bool {
        false
    }

    /// Is the immediate rotated (always false).
    #[must_use]
    pub const fn is_rotated(&self) -> bool {
        false
    }

    /// Create as `OpCodeT16::AddSubSp`.
    #[must_use]
    pub const fn create(inst_name: InstName, address: u64, op_code: u32) -> OpCodeT16 {
        OpCodeT16::AddSubSp(Self {
            base: base_t16(inst_name, address, op_code),
            immediate: (op_code & 0x7F) << 2,
        })
    }
}

// ---------------------------------------------------------------------------
// Adr
// ---------------------------------------------------------------------------

/// ADR (PC-relative address load).
#[derive(Debug, Clone, Copy)]
pub struct OpCodeT16Adr {
    pub base: OpCode32Base,
    pub rd: u32,
    pub immediate: i32,
}

impl OpCodeT16Adr {
    /// Create as `OpCodeT16::Adr`.
    #[must_use]
    pub const fn create(inst_name: InstName, address: u64, op_code: u32) -> OpCodeT16 {
        let base = base_t16(inst_name, address, op_code);
        let imm = ((op_code & 0xFF) << 2) as i32;
        let pc = base.get_pc() & 0xFFFF_FFFC;
        OpCodeT16::Adr(Self {
            base,
            rd: (op_code >> 8) & 7,
            immediate: pc as i32 + imm,
        })
    }
}

// ---------------------------------------------------------------------------
// AluImm8
// ---------------------------------------------------------------------------

/// ALU with 8-bit immediate (Rd = Rd op #imm8).
#[derive(Debug, Clone, Copy)]
pub struct OpCodeT16AluImm8 {
    pub base: OpCode32Base,
    pub rd: u32,
    pub rn: u32,
    pub immediate: u32,
    pub is_rotated: bool,
    pub set_flags: Option<bool>,
}

impl OpCodeT16AluImm8 {
    /// Create as `OpCodeT16::AluImm8`.
    #[must_use]
    pub const fn create(inst_name: InstName, address: u64, op_code: u32) -> OpCodeT16 {
        let rd = (op_code >> 8) & 0x7;
        OpCodeT16::AluImm8(Self {
            base: base_t16(inst_name, address, op_code),
            rd,
            rn: rd,
            immediate: op_code & 0xFF,
            is_rotated: false,
            set_flags: None,
        })
    }
}

// ---------------------------------------------------------------------------
// AluImmZero
// ---------------------------------------------------------------------------

/// ALU with zero immediate (MOV Rd, Rn -- encoding T1).
#[derive(Debug, Clone, Copy)]
pub struct OpCodeT16AluImmZero {
    pub base: OpCode32Base,
    pub rd: u32,
    pub rn: u32,
    pub immediate: u32,
    pub is_rotated: bool,
    pub set_flags: Option<bool>,
}

impl OpCodeT16AluImmZero {
    /// Create as `OpCodeT16::AluImmZero`.
    #[must_use]
    pub const fn create(inst_name: InstName, address: u64, op_code: u32) -> OpCodeT16 {
        OpCodeT16::AluImmZero(Self {
            base: base_t16(inst_name, address, op_code),
            rd: op_code & 0x7,
            rn: (op_code >> 3) & 0x7,
            immediate: 0,
            is_rotated: false,
            set_flags: None,
        })
    }
}

// ---------------------------------------------------------------------------
// AluRegHigh
// ---------------------------------------------------------------------------

/// ALU register operation using high registers (Rd, Rm can be R0-R15).
#[derive(Debug, Clone, Copy)]
pub struct OpCodeT16AluRegHigh {
    pub base: OpCode32Base,
    pub rd: u32,
    pub rn: u32,
    pub rm: u32,
    pub set_flags: Option<bool>,
}

impl OpCodeT16AluRegHigh {
    /// Create as `OpCodeT16::AluRegHigh`.
    #[must_use]
    pub const fn create(inst_name: InstName, address: u64, op_code: u32) -> OpCodeT16 {
        let rd = (op_code & 0x7) | ((op_code >> 4) & 0x8);
        OpCodeT16::AluRegHigh(Self {
            base: base_t16(inst_name, address, op_code),
            rd,
            rn: rd,
            rm: (op_code >> 3) & 0xF,
            set_flags: Some(false),
        })
    }
}

// ---------------------------------------------------------------------------
// AluRegLow
// ---------------------------------------------------------------------------

/// ALU register operation using low registers only (R0-R7).
#[derive(Debug, Clone, Copy)]
pub struct OpCodeT16AluRegLow {
    pub base: OpCode32Base,
    pub rd: u32,
    pub rn: u32,
    pub rm: u32,
    pub set_flags: Option<bool>,
}

impl OpCodeT16AluRegLow {
    /// Create as `OpCodeT16::AluRegLow`.
    #[must_use]
    pub const fn create(inst_name: InstName, address: u64, op_code: u32) -> OpCodeT16 {
        let rd = op_code & 0x7;
        OpCodeT16::AluRegLow(Self {
            base: base_t16(inst_name, address, op_code),
            rd,
            rn: rd,
            rm: (op_code >> 3) & 0x7,
            set_flags: None,
        })
    }
}

// ---------------------------------------------------------------------------
// AluUx
// ---------------------------------------------------------------------------

/// Extend instruction (UXTB/SXTB/UXTH/SXTH -- T16 encoding).
#[derive(Debug, Clone, Copy)]
pub struct OpCodeT16AluUx {
    pub base: OpCode32Base,
    pub rd: u32,
    pub rm: u32,
}

impl OpCodeT16AluUx {
    /// Rotation in bits (always 0 for T16).
    #[must_use]
    pub const fn rotate_bits(&self) -> u32 {
        0
    }

    /// Whether this is an add variant (always false for T16).
    #[must_use]
    pub const fn add(&self) -> bool {
        false
    }

    /// `SetFlags` (always false).
    #[must_use]
    pub const fn set_flags(&self) -> bool {
        false
    }

    /// Rn (not used, returns 0).
    #[must_use]
    pub const fn rn(&self) -> u32 {
        0
    }

    /// Create as `OpCodeT16::AluUx`.
    #[must_use]
    pub const fn create(inst_name: InstName, address: u64, op_code: u32) -> OpCodeT16 {
        OpCodeT16::AluUx(Self {
            base: base_t16(inst_name, address, op_code),
            rd: op_code & 0x7,
            rm: (op_code >> 3) & 0x7,
        })
    }
}

// ---------------------------------------------------------------------------
// BImm8
// ---------------------------------------------------------------------------

/// Conditional branch with 8-bit immediate offset.
#[derive(Debug, Clone, Copy)]
pub struct OpCodeT16BImm8 {
    pub base: OpCode32Base,
    pub immediate: i64,
}

impl OpCodeT16BImm8 {
    /// Create as `OpCodeT16::BImm8`.
    ///
    /// Note: This overrides the base condition with bits `[11:8]` of the opcode.
    #[must_use]
    pub const fn create(inst_name: InstName, address: u64, op_code: u32) -> OpCodeT16 {
        let mut base = base_t16(inst_name, address, op_code);
        base.cond = Condition::from_raw_truncate(((op_code >> 8) & 0xF) as u8);

        // Sign-extend 8-bit immediate, shift left by 1.
        let imm = ((op_code as i32) << 24) >> 23;
        let pc = base.get_pc();

        OpCodeT16::BImm8(Self {
            base,
            immediate: pc as i64 + imm as i64,
        })
    }
}

// ---------------------------------------------------------------------------
// BImm11
// ---------------------------------------------------------------------------

/// Unconditional branch with 11-bit immediate offset.
#[derive(Debug, Clone, Copy)]
pub struct OpCodeT16BImm11 {
    pub base: OpCode32Base,
    pub immediate: i64,
}

impl OpCodeT16BImm11 {
    /// Create as `OpCodeT16::BImm11`.
    #[must_use]
    pub const fn create(inst_name: InstName, address: u64, op_code: u32) -> OpCodeT16 {
        // Sign-extend 11-bit immediate, shift left by 1.
        let imm = ((op_code as i32) << 21) >> 20;
        let base = base_t16(inst_name, address, op_code);
        let pc = base.get_pc();

        OpCodeT16::BImm11(Self {
            base,
            immediate: pc as i64 + imm as i64,
        })
    }
}

// ---------------------------------------------------------------------------
// BImmCmp
// ---------------------------------------------------------------------------

/// Compare-and-branch (CBZ/CBNZ).
#[derive(Debug, Clone, Copy)]
pub struct OpCodeT16BImmCmp {
    pub base: OpCode32Base,
    pub rn: u32,
    pub immediate: i64,
}

impl OpCodeT16BImmCmp {
    /// Create as `OpCodeT16::BImmCmp`.
    #[must_use]
    pub const fn create(inst_name: InstName, address: u64, op_code: u32) -> OpCodeT16 {
        let base = base_t16(inst_name, address, op_code);
        let imm = ((op_code >> 2) & 0x3E) | ((op_code >> 3) & 0x40);
        let pc = base.get_pc();

        OpCodeT16::BImmCmp(Self {
            base,
            rn: op_code & 0x7,
            immediate: pc as i64 + imm as i64,
        })
    }
}

// ---------------------------------------------------------------------------
// BReg
// ---------------------------------------------------------------------------

/// Branch to register (BX Rm / BLX Rm).
#[derive(Debug, Clone, Copy)]
pub struct OpCodeT16BReg {
    pub base: OpCode32Base,
    pub rm: u32,
}

impl OpCodeT16BReg {
    /// Create as `OpCodeT16::BReg`.
    #[must_use]
    pub const fn create(inst_name: InstName, address: u64, op_code: u32) -> OpCodeT16 {
        OpCodeT16::BReg(Self {
            base: base_t16(inst_name, address, op_code),
            rm: (op_code >> 3) & 0xF,
        })
    }
}

// ---------------------------------------------------------------------------
// Exception
// ---------------------------------------------------------------------------

/// Exception generating instruction (SVC/BKPT -- 8-bit ID).
#[derive(Debug, Clone, Copy)]
pub struct OpCodeT16Exception {
    pub base: OpCode32Base,
    pub id: u32,
}

impl OpCodeT16Exception {
    /// Create as `OpCodeT16::Exception`.
    #[must_use]
    pub const fn create(inst_name: InstName, address: u64, op_code: u32) -> OpCodeT16 {
        OpCodeT16::Exception(Self {
            base: base_t16(inst_name, address, op_code),
            id: op_code & 0xFF,
        })
    }
}

// ---------------------------------------------------------------------------
// IfThen
// ---------------------------------------------------------------------------

/// Maximum number of conditions in an IT block.
const MAX_IT_CONDS: usize = 5;

/// If-Then block (IT instruction).
///
/// Stores up to 5 condition codes that apply to subsequent instructions.
/// Uses a fixed-size array instead of `Vec` to remain `Copy`.
#[derive(Debug, Clone, Copy)]
pub struct OpCodeT16IfThen {
    pub base: OpCode32Base,
    pub if_then_block_conds: [Condition; MAX_IT_CONDS],
    pub if_then_block_size: u8,
}

impl OpCodeT16IfThen {
    /// Get the condition slice for this IT block.
    #[must_use]
    pub fn conds(&self) -> &[Condition] {
        &self.if_then_block_conds[..self.if_then_block_size as usize]
    }

    /// Create as `OpCodeT16::IfThen`.
    #[must_use]
    pub const fn create(inst_name: InstName, address: u64, op_code: u32) -> OpCodeT16 {
        let mut conds = [Condition::Al; MAX_IT_CONDS];
        let mut count: u8 = 0;

        let cond = (op_code >> 4) & 0xF;
        let mut mask = op_code & 0xF;

        // First condition is always the base condition.
        conds[count as usize] = Condition::from_raw_truncate(cond as u8);
        count += 1;

        // Each subsequent condition: invert LSB based on mask bit.
        while (mask & 7) != 0 {
            let new_lsb = (mask >> 3) & 1;
            let new_cond = (cond & 0xE) | new_lsb;
            mask <<= 1;
            conds[count as usize] = Condition::from_raw_truncate(new_cond as u8);
            count += 1;
        }

        OpCodeT16::IfThen(Self {
            base: base_t16(inst_name, address, op_code),
            if_then_block_conds: conds,
            if_then_block_size: count,
        })
    }
}

// ---------------------------------------------------------------------------
// MemImm5
// ---------------------------------------------------------------------------

/// Memory with 5-bit immediate offset (LDR/STR/LDRB/STRB/LDRH/STRH).
#[derive(Debug, Clone, Copy)]
pub struct OpCodeT16MemImm5 {
    pub base: OpCode32Base,
    pub rt: u32,
    pub rn: u32,
    pub immediate: i32,
    pub is_load: bool,
}

impl OpCodeT16MemImm5 {
    /// Write-back (always false for T16 `MemImm5`).
    #[must_use]
    pub const fn w_back(&self) -> bool {
        false
    }

    /// Indexed (always true for T16 `MemImm5`).
    #[must_use]
    pub const fn index(&self) -> bool {
        true
    }

    /// Add (always true for T16 `MemImm5`).
    #[must_use]
    pub const fn add(&self) -> bool {
        true
    }

    /// Create as `OpCodeT16::MemImm5`.
    ///
    /// The immediate and `is_load` fields depend on `inst_name`.
    #[must_use]
    pub const fn create(inst_name: InstName, address: u64, op_code: u32) -> OpCodeT16 {
        let is_load = matches!(inst_name, InstName::Ldr | InstName::Ldrb | InstName::Ldrh);

        let immediate = match inst_name {
            InstName::Str | InstName::Ldr => (((op_code >> 6) & 0x1F) << 2) as i32,
            InstName::Strb | InstName::Ldrb => ((op_code >> 6) & 0x1F) as i32,
            InstName::Strh | InstName::Ldrh => (((op_code >> 6) & 0x1F) << 1) as i32,
            _ => 0,
        };

        OpCodeT16::MemImm5(Self {
            base: base_t16(inst_name, address, op_code),
            rt: op_code & 7,
            rn: (op_code >> 3) & 7,
            immediate,
            is_load,
        })
    }
}

// ---------------------------------------------------------------------------
// MemLit
// ---------------------------------------------------------------------------

/// Memory literal (PC-relative load, LDR Rt, `[PC, #imm]`).
#[derive(Debug, Clone, Copy)]
pub struct OpCodeT16MemLit {
    pub base: OpCode32Base,
    pub rt: u32,
    pub immediate: i32,
}

impl OpCodeT16MemLit {
    /// Rn (always PC).
    #[must_use]
    pub const fn rn(&self) -> u32 {
        PC_REG
    }

    /// Write-back (always false).
    #[must_use]
    pub const fn w_back(&self) -> bool {
        false
    }

    /// Is load (always true).
    #[must_use]
    pub const fn is_load(&self) -> bool {
        true
    }

    /// Indexed (always true).
    #[must_use]
    pub const fn index(&self) -> bool {
        true
    }

    /// Add (always true).
    #[must_use]
    pub const fn add(&self) -> bool {
        true
    }

    /// Create as `OpCodeT16::MemLit`.
    #[must_use]
    pub const fn create(inst_name: InstName, address: u64, op_code: u32) -> OpCodeT16 {
        OpCodeT16::MemLit(Self {
            base: base_t16(inst_name, address, op_code),
            rt: (op_code >> 8) & 7,
            immediate: ((op_code & 0xFF) << 2) as i32,
        })
    }
}

// ---------------------------------------------------------------------------
// MemMult
// ---------------------------------------------------------------------------

/// Load/store multiple (LDM/STM).
#[derive(Debug, Clone, Copy)]
pub struct OpCodeT16MemMult {
    pub base: OpCode32Base,
    pub rn: u32,
    pub register_mask: u32,
    pub post_offset: i32,
    pub is_load: bool,
    pub offset: i32,
}

impl OpCodeT16MemMult {
    /// Create as `OpCodeT16::MemMult`.
    ///
    /// The `is_load` field depends on `inst_name`.
    #[must_use]
    pub const fn create(inst_name: InstName, address: u64, op_code: u32) -> OpCodeT16 {
        let register_mask = op_code & 0xFF;
        let rn = (op_code >> 8) & 7;

        let reg_count = register_mask.count_ones();

        let is_load = matches!(inst_name, InstName::Ldm);

        OpCodeT16::MemMult(Self {
            base: base_t16(inst_name, address, op_code),
            rn,
            register_mask,
            offset: 0,
            post_offset: 4 * reg_count as i32,
            is_load,
        })
    }
}

// ---------------------------------------------------------------------------
// MemReg
// ---------------------------------------------------------------------------

/// Memory with register offset (LDR Rt, [Rn, Rm]).
#[derive(Debug, Clone, Copy)]
pub struct OpCodeT16MemReg {
    pub base: OpCode32Base,
    pub rt: u32,
    pub rn: u32,
    pub rm: u32,
    pub is_load: bool,
}

impl OpCodeT16MemReg {
    /// Write-back (always false).
    #[must_use]
    pub const fn w_back(&self) -> bool {
        false
    }

    /// Indexed (always true).
    #[must_use]
    pub const fn index(&self) -> bool {
        true
    }

    /// Add (always true).
    #[must_use]
    pub const fn add(&self) -> bool {
        true
    }

    /// Create as `OpCodeT16::MemReg`.
    #[must_use]
    pub const fn create(inst_name: InstName, address: u64, op_code: u32) -> OpCodeT16 {
        OpCodeT16::MemReg(Self {
            base: base_t16(inst_name, address, op_code),
            rt: op_code & 7,
            rn: (op_code >> 3) & 7,
            rm: (op_code >> 6) & 7,
            is_load: ((op_code >> 9) & 7) >= 3,
        })
    }
}

// ---------------------------------------------------------------------------
// MemSp
// ---------------------------------------------------------------------------

/// SP-relative memory (LDR/STR Rt, `[SP, #imm]`).
#[derive(Debug, Clone, Copy)]
pub struct OpCodeT16MemSp {
    pub base: OpCode32Base,
    pub rt: u32,
    pub immediate: i32,
    pub is_load: bool,
}

impl OpCodeT16MemSp {
    /// Rn (always SP).
    #[must_use]
    pub const fn rn(&self) -> u32 {
        SP_REG
    }

    /// Write-back (always false).
    #[must_use]
    pub const fn w_back(&self) -> bool {
        false
    }

    /// Indexed (always true).
    #[must_use]
    pub const fn index(&self) -> bool {
        true
    }

    /// Add (always true).
    #[must_use]
    pub const fn add(&self) -> bool {
        true
    }

    /// Create as `OpCodeT16::MemSp`.
    #[must_use]
    pub const fn create(inst_name: InstName, address: u64, op_code: u32) -> OpCodeT16 {
        OpCodeT16::MemSp(Self {
            base: base_t16(inst_name, address, op_code),
            rt: (op_code >> 8) & 7,
            is_load: ((op_code >> 11) & 1) != 0,
            immediate: ((op_code & 0xFF) << 2) as i32,
        })
    }
}

// ---------------------------------------------------------------------------
// MemStack
// ---------------------------------------------------------------------------

/// Stack push/pop (PUSH/POP).
#[derive(Debug, Clone, Copy)]
pub struct OpCodeT16MemStack {
    pub base: OpCode32Base,
    pub register_mask: u32,
    pub post_offset: i32,
    pub is_load: bool,
    pub offset: i32,
}

impl OpCodeT16MemStack {
    /// Rn (always SP).
    #[must_use]
    pub const fn rn(&self) -> u32 {
        SP_REG
    }

    /// Create as `OpCodeT16::MemStack`.
    ///
    /// Behavior depends on `inst_name` (Push vs Pop).
    #[must_use]
    pub const fn create(inst_name: InstName, address: u64, op_code: u32) -> OpCodeT16 {
        let extra = (op_code >> 8) & 1;

        let (register_mask, is_load, offset, post_offset) = match inst_name {
            InstName::Push => {
                let mask = (op_code & 0xFF) | (extra << 14);
                let reg_count = mask.count_ones() as i32;
                (mask, false, -4 * reg_count, -4 * reg_count)
            }
            InstName::Pop => {
                let mask = (op_code & 0xFF) | (extra << 15);
                let reg_count = mask.count_ones() as i32;
                (mask, true, 0, 4 * reg_count)
            }
            _ => {
                // Fallback: treat as undefined-like.
                (0, false, 0, 0)
            }
        };

        OpCodeT16::MemStack(Self {
            base: base_t16(inst_name, address, op_code),
            register_mask,
            post_offset,
            is_load,
            offset,
        })
    }
}

// ---------------------------------------------------------------------------
// ShiftImm
// ---------------------------------------------------------------------------

/// Shift by immediate (LSL/LSR/ASR Rd, Rm, #imm5).
#[derive(Debug, Clone, Copy)]
pub struct OpCodeT16ShiftImm {
    pub base: OpCode32Base,
    pub rd: u32,
    pub rm: u32,
    pub immediate: u32,
    pub shift_type: ShiftType,
    pub set_flags: Option<bool>,
}

impl OpCodeT16ShiftImm {
    /// Rn (alias for Rm in this encoding).
    #[must_use]
    pub const fn rn(&self) -> u32 {
        self.rm
    }

    /// Create as `OpCodeT16::ShiftImm`.
    #[must_use]
    pub const fn create(inst_name: InstName, address: u64, op_code: u32) -> OpCodeT16 {
        OpCodeT16::ShiftImm(Self {
            base: base_t16(inst_name, address, op_code),
            rd: op_code & 0x7,
            rm: (op_code >> 3) & 0x7,
            immediate: (op_code >> 6) & 0x1F,
            shift_type: ShiftType::from_raw_truncate(((op_code >> 11) & 3) as u8),
            set_flags: None,
        })
    }
}

// ---------------------------------------------------------------------------
// ShiftReg
// ---------------------------------------------------------------------------

/// Shift by register (LSL/LSR/ASR/ROR Rd, Rd, Rs).
#[derive(Debug, Clone, Copy)]
pub struct OpCodeT16ShiftReg {
    pub base: OpCode32Base,
    pub rd: u32,
    pub rm: u32,
    pub rn: u32,
    pub rs: u32,
    pub shift_type: ShiftType,
    pub set_flags: Option<bool>,
}

impl OpCodeT16ShiftReg {
    /// Create as `OpCodeT16::ShiftReg`.
    #[must_use]
    pub const fn create(inst_name: InstName, address: u64, op_code: u32) -> OpCodeT16 {
        let rd = op_code & 7;
        let rs = (op_code >> 3) & 7;
        OpCodeT16::ShiftReg(Self {
            base: base_t16(inst_name, address, op_code),
            rd,
            rm: rd,
            rn: rs,
            rs,
            shift_type: ShiftType::from_raw_truncate(
                (((op_code >> 6) & 1) | ((op_code >> 7) & 2)) as u8,
            ),
            set_flags: None,
        })
    }
}

// ---------------------------------------------------------------------------
// SpRel
// ---------------------------------------------------------------------------

/// SP-relative add (Rd = SP + #imm8 << 2).
#[derive(Debug, Clone, Copy)]
pub struct OpCodeT16SpRel {
    pub base: OpCode32Base,
    pub rd: u32,
    pub immediate: u32,
}

impl OpCodeT16SpRel {
    /// Rn (always SP).
    #[must_use]
    pub const fn rn(&self) -> u32 {
        SP_REG
    }

    /// `SetFlags` (always false).
    #[must_use]
    pub const fn set_flags(&self) -> bool {
        false
    }

    /// Is the immediate rotated (always false).
    #[must_use]
    pub const fn is_rotated(&self) -> bool {
        false
    }

    /// Create as `OpCodeT16::SpRel`.
    #[must_use]
    pub const fn create(inst_name: InstName, address: u64, op_code: u32) -> OpCodeT16 {
        OpCodeT16::SpRel(Self {
            base: base_t16(inst_name, address, op_code),
            rd: (op_code >> 8) & 0x7,
            immediate: (op_code & 0xFF) << 2,
        })
    }
}
