// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! ARM32 (A32) instruction opcode types.
//!
//! These types decode 32-bit ARM mode instructions. Each struct corresponds
//! to a C# `OpCode32*` class. The condition field is common to all A32
//! instructions (bits [31:28]).

// Bit manipulation on instruction words inherently requires wrapping casts.
#![allow(clippy::cast_possible_wrap)]
#![allow(clippy::cast_sign_loss)]
#![allow(clippy::cast_possible_truncation)]
#![allow(clippy::similar_names)]
#![allow(clippy::struct_excessive_bools)]
#![allow(missing_docs)] // Fields mirror C# property names; self-documenting.

use super::bit_utils;
use super::condition::Condition;
use super::decoder_helper;
use super::inst_name::InstName;
use super::shift_type::ShiftType;

/// PC register alias for ARM32.
const AARCH32_PC: u32 = 15;

// ---------------------------------------------------------------------------
// Base
// ---------------------------------------------------------------------------

/// Common fields for all A32 instructions.
#[derive(Debug, Clone, Copy)]
pub struct OpCode32Base {
    /// Instruction virtual address.
    pub address: u64,
    /// Raw 32-bit instruction word.
    pub raw_op_code: u32,
    /// Decoded instruction name.
    pub inst_name: InstName,
    /// Condition code (bits `[31:28]`).
    pub cond: Condition,
    /// Whether this is a Thumb instruction.
    pub is_thumb: bool,
}

impl OpCode32Base {
    /// Get the PC value as seen by the instruction (pipeline ahead).
    #[must_use]
    pub const fn get_pc(&self) -> u32 {
        if self.is_thumb {
            self.address as u32 + 4
        } else {
            self.address as u32 + 8
        }
    }
}

/// Create a base A32 opcode (ARM mode, condition from bits [31:28]).
const fn base32(inst_name: InstName, address: u64, op_code: u32) -> OpCode32Base {
    OpCode32Base {
        address,
        raw_op_code: op_code,
        inst_name,
        cond: Condition::from_raw_truncate((op_code >> 28) as u8),
        is_thumb: false,
    }
}

// ---------------------------------------------------------------------------
// A32 OpCode enum
// ---------------------------------------------------------------------------

/// Decoded ARM32 instruction.
#[derive(Debug, Clone, Copy)]
pub enum OpCode32 {
    /// Undefined / unrecognized.
    Undefined(OpCode32Base),
    /// Base (no extra fields -- used for Hint/NOP).
    Base(OpCode32Base),
    /// ALU register-register.
    Alu(OpCode32Alu),
    /// ALU with rotated immediate.
    AluImm(OpCode32AluImm),
    /// ALU with 16-bit immediate (MOVW/MOVT).
    AluImm16(OpCode32AluImm16),
    /// ALU with register operand.
    AluReg(OpCode32AluReg),
    /// ALU with register shifted by immediate.
    AluRsImm(OpCode32AluRsImm),
    /// ALU with register shifted by register.
    AluRsReg(OpCode32AluRsReg),
    /// Multiply-accumulate (MLA/MLS).
    AluMla(OpCode32AluMla),
    /// Unsigned/signed long multiply (UMULL/SMULL).
    AluUmull(OpCode32AluUmull),
    /// Byte/halfword extend with rotate (UXTB/SXTB etc.).
    AluUx(OpCode32AluUx),
    /// Bitfield insert/extract (BFI/BFC/UBFX/SBFX).
    AluBf(OpCode32AluBf),
    /// Branch with 24-bit immediate (B/BL/BLX).
    BImm(OpCode32BImm),
    /// Branch to register (BX/BLX reg).
    BReg(OpCode32BReg),
    /// Exception (SVC/SWI).
    Exception(OpCode32Exception),
    /// Memory with 12-bit immediate offset.
    MemImm(OpCode32MemImm),
    /// Memory with 8-bit immediate offset (LDRD/STRD etc.).
    MemImm8(OpCode32MemImm8),
    /// Memory with register offset.
    MemReg(OpCode32MemReg),
    /// Memory with register shifted by immediate offset.
    MemRsImm(OpCode32MemRsImm),
    /// Load exclusive.
    MemLdEx(OpCode32MemLdEx),
    /// Store exclusive.
    MemStEx(OpCode32MemStEx),
    /// Load/store multiple.
    MemMult(OpCode32MemMult),
    /// MRS (read status register).
    Mrs(OpCode32Mrs),
    /// MSR register (write status register).
    MsrReg(OpCode32MsrReg),
    /// Saturate (SSAT/USAT).
    Sat(OpCode32Sat),
    /// Saturate 16-bit (SSAT16/USAT16).
    Sat16(OpCode32Sat16),
    /// Coprocessor system (MRC/MCR).
    System(OpCode32System),
}

impl OpCode32 {
    /// Get the base fields.
    #[must_use]
    pub const fn base(&self) -> &OpCode32Base {
        match self {
            Self::Undefined(b) | Self::Base(b) => b,
            Self::Alu(v) => &v.base,
            Self::AluImm(v) => &v.alu.base,
            Self::AluImm16(v) => &v.alu.base,
            Self::AluReg(v) => &v.alu.base,
            Self::AluRsImm(v) => &v.alu.base,
            Self::AluRsReg(v) => &v.alu.base,
            Self::AluMla(v) => &v.base,
            Self::AluUmull(v) => &v.base,
            Self::AluUx(v) => &v.alu.alu.base,
            Self::AluBf(v) => &v.base,
            Self::BImm(v) => &v.base,
            Self::BReg(v) => &v.base,
            Self::Exception(v) => &v.base,
            Self::MemImm(v) => &v.mem.base,
            Self::MemImm8(v) => &v.mem.base,
            Self::MemReg(v) => &v.mem.base,
            Self::MemRsImm(v) => &v.mem.base,
            Self::MemLdEx(v) => &v.mem.base,
            Self::MemStEx(v) => &v.mem.base,
            Self::MemMult(v) => &v.base,
            Self::Mrs(v) => &v.base,
            Self::MsrReg(v) => &v.base,
            Self::Sat(v) => &v.base,
            Self::Sat16(v) => &v.base,
            Self::System(v) => &v.base,
        }
    }

    /// Instruction name.
    #[must_use]
    pub const fn inst_name(&self) -> InstName {
        self.base().inst_name
    }

    /// Instruction address.
    #[must_use]
    pub const fn address(&self) -> u64 {
        self.base().address
    }

    /// Create a base instruction with no extra fields (NOP/Hint/DMB etc.).
    #[must_use]
    pub const fn create(inst_name: InstName, address: u64, op_code: u32) -> Self {
        Self::Base(base32(inst_name, address, op_code))
    }

    /// Create an undefined instruction.
    #[must_use]
    pub const fn undefined(address: u64, op_code: u32) -> Self {
        Self::Undefined(OpCode32Base {
            address,
            raw_op_code: op_code,
            inst_name: InstName::Und,
            cond: Condition::Al,
            is_thumb: false,
        })
    }

    /// Return the `set_flags` field if this is an ALU-class opcode.
    #[must_use]
    pub const fn set_flags(&self) -> Option<bool> {
        match self {
            Self::Alu(v) => Some(v.set_flags),
            Self::AluImm(v) => Some(v.alu.set_flags),
            Self::AluImm16(v) => Some(v.alu.set_flags),
            Self::AluReg(v) => Some(v.alu.set_flags),
            Self::AluRsImm(v) => Some(v.alu.set_flags),
            Self::AluRsReg(v) => Some(v.alu.set_flags),
            Self::AluMla(v) => Some(v.set_flags),
            Self::AluUmull(v) => Some(v.set_flags),
            Self::AluUx(v) => Some(v.alu.alu.set_flags),
            _ => None,
        }
    }

    /// Return the `rn` source register if this is an ALU-class opcode.
    #[must_use]
    pub const fn alu_rn(&self) -> Option<u32> {
        match self {
            Self::Alu(v) => Some(v.rn),
            Self::AluImm(v) => Some(v.alu.rn),
            Self::AluImm16(v) => Some(v.alu.rn),
            Self::AluReg(v) => Some(v.alu.rn),
            Self::AluRsImm(v) => Some(v.alu.rn),
            Self::AluRsReg(v) => Some(v.alu.rn),
            Self::AluMla(v) => Some(v.rn),
            Self::AluUx(v) => Some(v.alu.alu.rn),
            Self::AluBf(v) => Some(v.rn),
            Self::Sat(v) => Some(v.rn),
            Self::Sat16(v) => Some(v.rn),
            _ => None,
        }
    }

    /// Return the `rd` destination register if this is an ALU-class opcode.
    #[must_use]
    pub const fn alu_rd(&self) -> Option<u32> {
        match self {
            Self::Alu(v) => Some(v.rd),
            Self::AluImm(v) => Some(v.alu.rd),
            Self::AluImm16(v) => Some(v.alu.rd),
            Self::AluReg(v) => Some(v.alu.rd),
            Self::AluRsImm(v) => Some(v.alu.rd),
            Self::AluRsReg(v) => Some(v.alu.rd),
            Self::AluMla(v) => Some(v.rd),
            Self::AluUx(v) => Some(v.alu.alu.rd),
            Self::AluBf(v) => Some(v.rd),
            Self::Sat(v) => Some(v.rd),
            Self::Sat16(v) => Some(v.rd),
            _ => None,
        }
    }

    /// Return the `rm` source register if this is an ALU register-class opcode.
    #[must_use]
    pub const fn alu_rm(&self) -> Option<u32> {
        match self {
            Self::AluReg(v) => Some(v.rm),
            Self::AluRsImm(v) => Some(v.rm),
            Self::AluRsReg(v) => Some(v.rm),
            Self::AluMla(v) => Some(v.rm),
            Self::AluUx(v) => Some(v.alu.rm),
            _ => None,
        }
    }

    /// Static target address if this is a direct branch immediate (`B`/`BL`/`BLX`).
    #[must_use]
    pub const fn direct_branch_target(&self) -> Option<u64> {
        match self {
            Self::BImm(v) => Some(v.immediate as u64),
            _ => None,
        }
    }

    /// Whether this A32 instruction can transfer control flow (explicit branch,
    /// ALU write to PC, or load/writeback targeting PC). Mirrors C# `Decoder.IsAarch32Branch`.
    #[must_use]
    pub const fn is_branch(&self) -> bool {
        if matches!(self, Self::BImm(_) | Self::BReg(_)) {
            return true;
        }
        if let Some(rd) = self.alu_rd() {
            if rd == AARCH32_PC
                && !matches!(
                    self.inst_name(),
                    InstName::Tst | InstName::Teq | InstName::Cmp | InstName::Cmn
                )
            {
                return true;
            }
        }
        match self {
            Self::MemImm(v) => {
                let rt = if v.mem.rt == 14 && matches!(self.inst_name(), InstName::Ldrd) {
                    AARCH32_PC
                } else {
                    v.mem.rt
                };
                (rt == AARCH32_PC && v.mem.is_load) || (v.mem.rn == AARCH32_PC && v.mem.w_back)
            }
            Self::MemImm8(v) => {
                let rt = if v.mem.rt == 14 && matches!(self.inst_name(), InstName::Ldrd) {
                    AARCH32_PC
                } else {
                    v.mem.rt
                };
                (rt == AARCH32_PC && v.mem.is_load) || (v.mem.rn == AARCH32_PC && v.mem.w_back)
            }
            Self::MemReg(v) => {
                let rt = if v.mem.rt == 14 && matches!(self.inst_name(), InstName::Ldrd) {
                    AARCH32_PC
                } else {
                    v.mem.rt
                };
                (rt == AARCH32_PC && v.mem.is_load) || (v.mem.rn == AARCH32_PC && v.mem.w_back)
            }
            Self::MemRsImm(v) => {
                let rt = if v.mem.rt == 14 && matches!(self.inst_name(), InstName::Ldrd) {
                    AARCH32_PC
                } else {
                    v.mem.rt
                };
                (rt == AARCH32_PC && v.mem.is_load) || (v.mem.rn == AARCH32_PC && v.mem.w_back)
            }
            Self::MemLdEx(v) => v.mem.rt == AARCH32_PC,
            Self::MemMult(v) => {
                let writes_pc = (v.register_mask & (1 << AARCH32_PC)) != 0;
                (writes_pc && v.is_load) || (v.rn == AARCH32_PC && v.post_offset != 0)
            }
            _ => false,
        }
    }

    /// Whether this A32 instruction is an unconditional control transfer.
    #[must_use]
    pub const fn is_unconditional_branch(&self) -> bool {
        self.is_branch() && matches!(self.base().cond, Condition::Al | Condition::Nv)
    }
}

// ---------------------------------------------------------------------------
// A32 type: MakeOp32
// ---------------------------------------------------------------------------

/// Factory function type for A32 opcodes.
pub type MakeOp32 = fn(InstName, u64, u32) -> OpCode32;

// ---------------------------------------------------------------------------
// ALU types
// ---------------------------------------------------------------------------

/// Base ALU (`Rd`, `Rn`, `SetFlags`).
#[derive(Debug, Clone, Copy)]
pub struct OpCode32Alu {
    pub base: OpCode32Base,
    pub rd: u32,
    pub rn: u32,
    pub set_flags: bool,
}

impl OpCode32Alu {
    const fn decode(inst_name: InstName, address: u64, op_code: u32) -> Self {
        Self {
            base: base32(inst_name, address, op_code),
            rd: (op_code >> 12) & 0xF,
            rn: (op_code >> 16) & 0xF,
            set_flags: (op_code >> 20) & 1 != 0,
        }
    }

    /// Create as `OpCode32::Alu`.
    #[must_use]
    pub const fn create(inst_name: InstName, address: u64, op_code: u32) -> OpCode32 {
        OpCode32::Alu(Self::decode(inst_name, address, op_code))
    }
}

/// ALU with rotated 8-bit immediate.
#[derive(Debug, Clone, Copy)]
pub struct OpCode32AluImm {
    pub alu: OpCode32Alu,
    pub immediate: u32,
    pub is_rotated: bool,
}

impl OpCode32AluImm {
    /// Create as `OpCode32::AluImm`.
    #[must_use]
    pub fn create(inst_name: InstName, address: u64, op_code: u32) -> OpCode32 {
        let alu = OpCode32Alu::decode(inst_name, address, op_code);
        let value = op_code & 0xFF;
        let shift = (op_code >> 8) & 0xF;
        let immediate = bit_utils::rotate_right(u64::from(value), shift * 2, 32) as u32;
        OpCode32::AluImm(Self {
            alu,
            immediate,
            is_rotated: shift != 0,
        })
    }
}

/// ALU with 16-bit immediate (MOVW/MOVT).
#[derive(Debug, Clone, Copy)]
pub struct OpCode32AluImm16 {
    pub alu: OpCode32Alu,
    pub immediate: u32,
}

impl OpCode32AluImm16 {
    /// Create as `OpCode32::AluImm16`.
    #[must_use]
    pub const fn create(inst_name: InstName, address: u64, op_code: u32) -> OpCode32 {
        let alu = OpCode32Alu::decode(inst_name, address, op_code);
        let imm12 = op_code & 0xFFF;
        let imm4 = (op_code >> 16) & 0xF;
        OpCode32::AluImm16(Self {
            alu,
            immediate: (imm4 << 12) | imm12,
        })
    }
}

/// ALU with register operand.
#[derive(Debug, Clone, Copy)]
pub struct OpCode32AluReg {
    pub alu: OpCode32Alu,
    pub rm: u32,
}

impl OpCode32AluReg {
    const fn decode(inst_name: InstName, address: u64, op_code: u32) -> Self {
        Self {
            alu: OpCode32Alu::decode(inst_name, address, op_code),
            rm: op_code & 0xF,
        }
    }

    /// Create as `OpCode32::AluReg`.
    #[must_use]
    pub const fn create(inst_name: InstName, address: u64, op_code: u32) -> OpCode32 {
        OpCode32::AluReg(Self::decode(inst_name, address, op_code))
    }
}

/// ALU with register shifted by immediate.
#[derive(Debug, Clone, Copy)]
pub struct OpCode32AluRsImm {
    pub alu: OpCode32Alu,
    pub rm: u32,
    pub immediate: u32,
    pub shift_type: ShiftType,
}

impl OpCode32AluRsImm {
    /// Create as `OpCode32::AluRsImm`.
    #[must_use]
    pub const fn create(inst_name: InstName, address: u64, op_code: u32) -> OpCode32 {
        let alu = OpCode32Alu::decode(inst_name, address, op_code);
        OpCode32::AluRsImm(Self {
            alu,
            rm: op_code & 0xF,
            immediate: (op_code >> 7) & 0x1F,
            shift_type: ShiftType::from_raw_truncate(((op_code >> 5) & 3) as u8),
        })
    }
}

/// ALU with register shifted by register.
#[derive(Debug, Clone, Copy)]
pub struct OpCode32AluRsReg {
    pub alu: OpCode32Alu,
    pub rm: u32,
    pub rs: u32,
    pub shift_type: ShiftType,
}

impl OpCode32AluRsReg {
    /// Create as `OpCode32::AluRsReg`.
    #[must_use]
    pub const fn create(inst_name: InstName, address: u64, op_code: u32) -> OpCode32 {
        let alu = OpCode32Alu::decode(inst_name, address, op_code);
        OpCode32::AluRsReg(Self {
            alu,
            rm: op_code & 0xF,
            rs: (op_code >> 8) & 0xF,
            shift_type: ShiftType::from_raw_truncate(((op_code >> 5) & 3) as u8),
        })
    }
}

/// Multiply-accumulate (MLA/MLS/MUL etc.).
#[derive(Debug, Clone, Copy)]
pub struct OpCode32AluMla {
    pub base: OpCode32Base,
    pub rn: u32,
    pub rm: u32,
    pub ra: u32,
    pub rd: u32,
    pub n_high: bool,
    pub m_high: bool,
    pub r: bool,
    pub set_flags: bool,
}

impl OpCode32AluMla {
    /// Create as `OpCode32::AluMla`.
    #[must_use]
    pub const fn create(inst_name: InstName, address: u64, op_code: u32) -> OpCode32 {
        OpCode32::AluMla(Self {
            base: base32(inst_name, address, op_code),
            rn: op_code & 0xF,
            rm: (op_code >> 8) & 0xF,
            ra: (op_code >> 12) & 0xF,
            rd: (op_code >> 16) & 0xF,
            r: (op_code >> 5) & 1 != 0,
            n_high: (op_code >> 5) & 1 != 0,
            m_high: (op_code >> 6) & 1 != 0,
            set_flags: (op_code >> 20) & 1 != 0,
        })
    }
}

/// Unsigned/signed long multiply (UMULL/SMULL/UMLAL/SMLAL).
#[derive(Debug, Clone, Copy)]
pub struct OpCode32AluUmull {
    pub base: OpCode32Base,
    pub rd_lo: u32,
    pub rd_hi: u32,
    pub rn: u32,
    pub rm: u32,
    pub n_high: bool,
    pub m_high: bool,
    pub set_flags: bool,
}

impl OpCode32AluUmull {
    /// Create as `OpCode32::AluUmull`.
    #[must_use]
    pub const fn create(inst_name: InstName, address: u64, op_code: u32) -> OpCode32 {
        OpCode32::AluUmull(Self {
            base: base32(inst_name, address, op_code),
            rd_lo: (op_code >> 12) & 0xF,
            rd_hi: (op_code >> 16) & 0xF,
            rm: (op_code >> 8) & 0xF,
            rn: op_code & 0xF,
            n_high: (op_code >> 5) & 1 != 0,
            m_high: (op_code >> 6) & 1 != 0,
            set_flags: (op_code >> 20) & 1 != 0,
        })
    }
}

/// Byte/halfword extend with optional rotation (UXTB/SXTB/UXTH/SXTH etc.).
#[derive(Debug, Clone, Copy)]
pub struct OpCode32AluUx {
    pub alu: OpCode32AluReg,
    pub rotate: u32,
}

impl OpCode32AluUx {
    /// Rotation in bits (rotate * 8).
    #[must_use]
    pub const fn rotate_bits(&self) -> u32 {
        self.rotate * 8
    }

    /// Whether this is an add variant (Rn != PC).
    #[must_use]
    pub const fn add(&self) -> bool {
        self.alu.alu.rn != AARCH32_PC
    }

    /// Create as `OpCode32::AluUx`.
    #[must_use]
    pub const fn create(inst_name: InstName, address: u64, op_code: u32) -> OpCode32 {
        OpCode32::AluUx(Self {
            alu: OpCode32AluReg::decode(inst_name, address, op_code),
            rotate: (op_code >> 10) & 3,
        })
    }
}

/// Bitfield insert/extract (BFI/BFC/UBFX/SBFX).
#[derive(Debug, Clone, Copy)]
pub struct OpCode32AluBf {
    pub base: OpCode32Base,
    pub rd: u32,
    pub rn: u32,
    pub msb: u32,
    pub lsb: u32,
}

impl OpCode32AluBf {
    /// Create as `OpCode32::AluBf`.
    #[must_use]
    pub const fn create(inst_name: InstName, address: u64, op_code: u32) -> OpCode32 {
        OpCode32::AluBf(Self {
            base: base32(inst_name, address, op_code),
            rd: (op_code >> 12) & 0xF,
            rn: op_code & 0xF,
            msb: (op_code >> 16) & 0x1F,
            lsb: (op_code >> 7) & 0x1F,
        })
    }
}

// ---------------------------------------------------------------------------
// Branch types
// ---------------------------------------------------------------------------

/// Branch with 24-bit immediate.
#[derive(Debug, Clone, Copy)]
pub struct OpCode32BImm {
    pub base: OpCode32Base,
    pub immediate: i64,
}

impl OpCode32BImm {
    /// Create as `OpCode32::BImm`.
    #[must_use]
    pub const fn create(inst_name: InstName, address: u64, op_code: u32) -> OpCode32 {
        let b = base32(inst_name, address, op_code);
        let mut pc = b.get_pc();

        // When condition is Nv, the instruction is BLX to Thumb mode.
        if !matches!(b.cond, Condition::Nv) {
            pc &= !3;
        }

        let mut immediate = pc as i64 + decoder_helper::decode_imm24_2(op_code as i32);

        if matches!(b.cond, Condition::Nv) {
            let h = ((op_code >> 23) & 2) as i64;
            immediate |= h;
        }

        OpCode32::BImm(Self { base: b, immediate })
    }
}

/// Branch to register (BX/BLX reg).
#[derive(Debug, Clone, Copy)]
pub struct OpCode32BReg {
    pub base: OpCode32Base,
    pub rm: u32,
}

impl OpCode32BReg {
    /// Create as `OpCode32::BReg`.
    #[must_use]
    pub const fn create(inst_name: InstName, address: u64, op_code: u32) -> OpCode32 {
        OpCode32::BReg(Self {
            base: base32(inst_name, address, op_code),
            rm: op_code & 0xF,
        })
    }
}

// ---------------------------------------------------------------------------
// Exception
// ---------------------------------------------------------------------------

/// Exception generating instruction (SVC/SWI).
#[derive(Debug, Clone, Copy)]
pub struct OpCode32Exception {
    pub base: OpCode32Base,
    pub id: u32,
}

impl OpCode32Exception {
    /// Create as `OpCode32::Exception`.
    #[must_use]
    pub const fn create(inst_name: InstName, address: u64, op_code: u32) -> OpCode32 {
        OpCode32::Exception(Self {
            base: base32(inst_name, address, op_code),
            id: op_code & 0xFF_FFFF,
        })
    }
}

// ---------------------------------------------------------------------------
// Memory types
// ---------------------------------------------------------------------------

/// Base memory fields (shared by all memory variants).
#[derive(Debug, Clone, Copy)]
pub struct OpCode32Mem {
    pub base: OpCode32Base,
    pub rt: u32,
    pub rn: u32,
    pub immediate: i32,
    pub index: bool,
    pub add: bool,
    pub w_back: bool,
    pub unprivileged: bool,
    pub is_load: bool,
}

impl OpCode32Mem {
    const fn decode(inst_name: InstName, address: u64, op_code: u32) -> Self {
        let p = (op_code >> 24) & 1 != 0;
        let u = (op_code >> 23) & 1 != 0;
        let w = (op_code >> 21) & 1 != 0;
        let is_load = (op_code >> 20) & 1 != 0;

        // Ldrd is always a load even if bit 20 says otherwise.
        let is_load_final = is_load || matches!(inst_name, InstName::Ldrd);

        Self {
            base: base32(inst_name, address, op_code),
            rt: (op_code >> 12) & 0xF,
            rn: (op_code >> 16) & 0xF,
            immediate: 0,
            index: p,
            add: u,
            w_back: !p || w,
            unprivileged: !p && w,
            is_load: is_load_final,
        }
    }
}

/// Memory with 12-bit immediate offset (LDR/STR).
#[derive(Debug, Clone, Copy)]
pub struct OpCode32MemImm {
    pub mem: OpCode32Mem,
}

impl OpCode32MemImm {
    /// Create as `OpCode32::MemImm`.
    #[must_use]
    pub const fn create(inst_name: InstName, address: u64, op_code: u32) -> OpCode32 {
        let mut mem = OpCode32Mem::decode(inst_name, address, op_code);
        mem.immediate = (op_code & 0xFFF) as i32;
        OpCode32::MemImm(Self { mem })
    }
}

/// Memory with 8-bit split immediate (LDRD/STRD/LDRH/STRH etc.).
#[derive(Debug, Clone, Copy)]
pub struct OpCode32MemImm8 {
    pub mem: OpCode32Mem,
}

impl OpCode32MemImm8 {
    /// Create as `OpCode32::MemImm8`.
    #[must_use]
    pub const fn create(inst_name: InstName, address: u64, op_code: u32) -> OpCode32 {
        let mut mem = OpCode32Mem::decode(inst_name, address, op_code);
        let imm4l = op_code & 0xF;
        let imm4h = (op_code >> 8) & 0xF;
        mem.immediate = (imm4l | (imm4h << 4)) as i32;
        OpCode32::MemImm8(Self { mem })
    }
}

/// Memory with register offset.
#[derive(Debug, Clone, Copy)]
pub struct OpCode32MemReg {
    pub mem: OpCode32Mem,
    pub rm: u32,
}

impl OpCode32MemReg {
    /// Create as `OpCode32::MemReg`.
    #[must_use]
    pub const fn create(inst_name: InstName, address: u64, op_code: u32) -> OpCode32 {
        OpCode32::MemReg(Self {
            mem: OpCode32Mem::decode(inst_name, address, op_code),
            rm: op_code & 0xF,
        })
    }
}

/// Memory with register shifted by immediate.
#[derive(Debug, Clone, Copy)]
pub struct OpCode32MemRsImm {
    pub mem: OpCode32Mem,
    pub rm: u32,
    pub shift_type: ShiftType,
}

impl OpCode32MemRsImm {
    /// Create as `OpCode32::MemRsImm`.
    #[must_use]
    pub const fn create(inst_name: InstName, address: u64, op_code: u32) -> OpCode32 {
        let mut mem = OpCode32Mem::decode(inst_name, address, op_code);
        mem.immediate = ((op_code >> 7) & 0x1F) as i32;
        OpCode32::MemRsImm(Self {
            mem,
            rm: op_code & 0xF,
            shift_type: ShiftType::from_raw_truncate(((op_code >> 5) & 3) as u8),
        })
    }
}

/// Load exclusive (LDREX).
#[derive(Debug, Clone, Copy)]
pub struct OpCode32MemLdEx {
    pub mem: OpCode32Mem,
    pub rd: u32,
}

impl OpCode32MemLdEx {
    /// Create as `OpCode32::MemLdEx`.
    #[must_use]
    pub const fn create(inst_name: InstName, address: u64, op_code: u32) -> OpCode32 {
        OpCode32::MemLdEx(Self {
            mem: OpCode32Mem::decode(inst_name, address, op_code),
            rd: op_code & 0xF,
        })
    }
}

/// Store exclusive (STREX).
#[derive(Debug, Clone, Copy)]
pub struct OpCode32MemStEx {
    pub mem: OpCode32Mem,
    pub rd: u32,
}

impl OpCode32MemStEx {
    /// Create as `OpCode32::MemStEx`.
    #[must_use]
    pub const fn create(inst_name: InstName, address: u64, op_code: u32) -> OpCode32 {
        let mut mem = OpCode32Mem::decode(inst_name, address, op_code);
        let rd = (op_code >> 12) & 0xF;
        mem.rt = op_code & 0xF;
        OpCode32::MemStEx(Self { mem, rd })
    }
}

/// Load/store multiple (LDM/STM).
#[derive(Debug, Clone, Copy)]
pub struct OpCode32MemMult {
    pub base: OpCode32Base,
    pub rn: u32,
    pub register_mask: u32,
    pub offset: i32,
    pub post_offset: i32,
    pub is_load: bool,
}

impl OpCode32MemMult {
    /// Create as `OpCode32::MemMult`.
    #[must_use]
    pub const fn create(inst_name: InstName, address: u64, op_code: u32) -> OpCode32 {
        let b = base32(inst_name, address, op_code);
        let is_load = (op_code >> 20) & 1 != 0;
        let w = (op_code >> 21) & 1 != 0;
        let u = (op_code >> 23) & 1 != 0;
        let p = (op_code >> 24) & 1 != 0;

        let register_mask = op_code & 0xFFFF;
        let regs_size = register_mask.count_ones() as i32 * 4;

        let mut offset: i32 = 0;
        if !u {
            offset -= regs_size;
        }
        if u == p {
            offset += 4;
        }

        let post_offset = if w {
            if u { regs_size } else { -regs_size }
        } else {
            0
        };

        OpCode32::MemMult(Self {
            base: b,
            rn: (op_code >> 16) & 0xF,
            register_mask,
            offset,
            post_offset,
            is_load,
        })
    }
}

// ---------------------------------------------------------------------------
// System / Status register types
// ---------------------------------------------------------------------------

/// MRS (read status register).
#[derive(Debug, Clone, Copy)]
pub struct OpCode32Mrs {
    pub base: OpCode32Base,
    pub r: bool,
    pub rd: u32,
}

impl OpCode32Mrs {
    /// Create as `OpCode32::Mrs`.
    #[must_use]
    pub const fn create(inst_name: InstName, address: u64, op_code: u32) -> OpCode32 {
        OpCode32::Mrs(Self {
            base: base32(inst_name, address, op_code),
            r: (op_code >> 22) & 1 != 0,
            rd: (op_code >> 12) & 0xF,
        })
    }
}

/// MSR register (write status register).
#[derive(Debug, Clone, Copy)]
pub struct OpCode32MsrReg {
    pub base: OpCode32Base,
    pub r: bool,
    pub mask: u32,
    pub rd: u32,
    pub banked: bool,
    pub rn: u32,
}

impl OpCode32MsrReg {
    /// Create as `OpCode32::MsrReg`.
    #[must_use]
    pub const fn create(inst_name: InstName, address: u64, op_code: u32) -> OpCode32 {
        let rn = op_code & 0xF;
        let mask = (op_code >> 16) & 0xF;

        // If Rn == PC or mask == 0, this is undefined.
        if rn == AARCH32_PC || mask == 0 {
            return OpCode32::undefined(address, op_code);
        }

        OpCode32::MsrReg(Self {
            base: base32(inst_name, address, op_code),
            r: (op_code >> 22) & 1 != 0,
            mask,
            rd: (op_code >> 12) & 0xF,
            banked: (op_code >> 9) & 1 != 0,
            rn,
        })
    }
}

/// Saturate (SSAT/USAT).
#[derive(Debug, Clone, Copy)]
pub struct OpCode32Sat {
    pub base: OpCode32Base,
    pub rn: u32,
    pub imm5: u32,
    pub rd: u32,
    pub sat_imm: u32,
    pub shift_type: ShiftType,
}

impl OpCode32Sat {
    /// Create as `OpCode32::Sat`.
    #[must_use]
    pub const fn create(inst_name: InstName, address: u64, op_code: u32) -> OpCode32 {
        OpCode32::Sat(Self {
            base: base32(inst_name, address, op_code),
            rn: op_code & 0xF,
            imm5: (op_code >> 7) & 0x1F,
            rd: (op_code >> 12) & 0xF,
            sat_imm: (op_code >> 16) & 0x1F,
            shift_type: ShiftType::from_raw_truncate(((op_code >> 5) & 2) as u8),
        })
    }
}

/// Saturate 16-bit (SSAT16/USAT16).
#[derive(Debug, Clone, Copy)]
pub struct OpCode32Sat16 {
    pub base: OpCode32Base,
    pub rn: u32,
    pub rd: u32,
    pub sat_imm: u32,
}

impl OpCode32Sat16 {
    /// Create as `OpCode32::Sat16`.
    #[must_use]
    pub const fn create(inst_name: InstName, address: u64, op_code: u32) -> OpCode32 {
        OpCode32::Sat16(Self {
            base: base32(inst_name, address, op_code),
            rn: op_code & 0xF,
            rd: (op_code >> 12) & 0xF,
            sat_imm: (op_code >> 16) & 0xF,
        })
    }
}

/// Coprocessor system (MRC/MCR/MRRC/MCRR).
#[derive(Debug, Clone, Copy)]
pub struct OpCode32System {
    pub base: OpCode32Base,
    pub opc1: u32,
    pub cr_n: u32,
    pub rt: u32,
    pub opc2: u32,
    pub cr_m: u32,
    pub mrrc_op: u32,
    pub coproc: u32,
}

impl OpCode32System {
    /// Create as `OpCode32::System`.
    #[must_use]
    pub const fn create(inst_name: InstName, address: u64, op_code: u32) -> OpCode32 {
        OpCode32::System(Self {
            base: base32(inst_name, address, op_code),
            opc1: (op_code >> 21) & 7,
            cr_n: (op_code >> 16) & 0xF,
            rt: (op_code >> 12) & 0xF,
            opc2: (op_code >> 5) & 7,
            cr_m: op_code & 0xF,
            mrrc_op: (op_code >> 4) & 0xF,
            coproc: (op_code >> 8) & 0xF,
        })
    }
}
