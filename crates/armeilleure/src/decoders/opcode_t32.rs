// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! Thumb-2 (T32) instruction opcode types.
//!
//! These types decode 32-bit Thumb mode instructions. Each struct corresponds
//! to a C# `OpCodeT32*` class. T32 instructions always set `Cond = Al` and
//! `is_thumb = true`, with the instruction size being 4 bytes.

// Bit manipulation on instruction words inherently requires wrapping casts.
#![allow(clippy::cast_possible_wrap)]
#![allow(clippy::cast_sign_loss)]
#![allow(clippy::cast_possible_truncation)]
#![allow(clippy::similar_names)]
#![allow(clippy::struct_excessive_bools)]
#![allow(clippy::unused_self)] // Constant-returning methods match C# interface properties.
#![allow(missing_docs)] // Fields mirror C# property names; self-documenting.

use super::bit_utils;
use super::condition::Condition;
use super::inst_name::InstName;
use super::opcode32::{OpCode32Base, OpCode32Mrs, OpCode32MsrReg, OpCode32System};
use super::shift_type::ShiftType;

/// PC register alias for ARM32.
const PC_REG: u32 = 15;

// ---------------------------------------------------------------------------
// Factor table for T32 modified immediate
// ---------------------------------------------------------------------------

/// Factor table used by `T32AluImm` to expand modified immediates.
/// Corresponds to C# `Vector128.Create(1, 0x00010001, 0x01000100, 0x01010101)`.
const FACTOR_TABLE: [u32; 4] = [1, 0x0001_0001, 0x0100_0100, 0x0101_0101];

// ---------------------------------------------------------------------------
// Base helper
// ---------------------------------------------------------------------------

/// Create a T32 base opcode (Thumb mode, Cond = Al, 4-byte instruction).
const fn base_t32(inst_name: InstName, address: u64, op_code: u32) -> OpCode32Base {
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

/// Factory function signature for constructing a T32 opcode from raw fields.
pub type MakeOpT32 = fn(InstName, u64, u32) -> OpCodeT32;

// ---------------------------------------------------------------------------
// T32 OpCode enum
// ---------------------------------------------------------------------------

/// Decoded Thumb-2 (32-bit) instruction.
#[derive(Debug, Clone, Copy)]
pub enum OpCodeT32 {
    /// Undefined / unrecognized.
    Undefined(OpCode32Base),
    /// Base (no extra fields).
    Base(OpCode32Base),
    /// ALU base (Rd, Rn, `SetFlags`).
    Alu(OpCodeT32Alu),
    /// ALU with modified immediate.
    AluImm(OpCodeT32AluImm),
    /// ALU with 12-bit plain immediate.
    AluImm12(OpCodeT32AluImm12),
    /// Multiply-accumulate.
    AluMla(OpCodeT32AluMla),
    /// ALU with register operand.
    AluReg(OpCodeT32AluReg),
    /// ALU with register shifted by immediate.
    AluRsImm(OpCodeT32AluRsImm),
    /// Unsigned/signed long multiply.
    AluUmull(OpCodeT32AluUmull),
    /// Bitfield insert/extract.
    AluBf(OpCodeT32AluBf),
    /// Byte/halfword extend with rotate.
    AluUx(OpCodeT32AluUx),
    /// Shift by register.
    ShiftReg(OpCodeT32ShiftReg),
    /// Conditional branch with 20-bit immediate.
    BImm20(OpCodeT32BImm20),
    /// Branch with 24-bit immediate (B/BL/BLX).
    BImm24(OpCodeT32BImm24),
    /// Memory with 8-bit immediate.
    MemImm8(OpCodeT32MemImm8),
    /// Memory with 12-bit immediate.
    MemImm12(OpCodeT32MemImm12),
    /// Memory with 8-bit immediate (double-word).
    MemImm8D(OpCodeT32MemImm8D),
    /// Load exclusive.
    MemLdEx(OpCodeT32MemLdEx),
    /// Store exclusive.
    MemStEx(OpCodeT32MemStEx),
    /// Load/store multiple.
    MemMult(OpCodeT32MemMult),
    /// Memory with register shifted by immediate.
    MemRsImm(OpCodeT32MemRsImm),
    /// Move 16-bit immediate (MOVW/MOVT).
    MovImm16(OpCodeT32MovImm16),
    /// Table branch (TBB/TBH).
    Tb(OpCodeT32Tb),
    /// Coprocessor system instruction (MRC/MCR/MRRC).
    System(OpCode32System),
    /// Move status register to register (MRS).
    Mrs(OpCode32Mrs),
    /// Move register to status register (MSR).
    MsrReg(OpCode32MsrReg),
}

impl OpCodeT32 {
    /// Create a base instruction with no extra fields (NOP/Hint/Barrier etc.).
    #[must_use]
    pub const fn create(inst_name: InstName, address: u64, op_code: u32) -> Self {
        Self::Base(base_t32(inst_name, address, op_code))
    }

    /// Create a Thumb-2 coprocessor system instruction (`MRC`/`MCR`/`MRRC`).
    #[must_use]
    pub const fn create_system(inst_name: InstName, address: u64, op_code: u32) -> Self {
        Self::System(OpCode32System {
            base: base_t32(inst_name, address, op_code),
            opc1: (op_code >> 21) & 7,
            cr_n: (op_code >> 16) & 0xF,
            rt: (op_code >> 12) & 0xF,
            opc2: (op_code >> 5) & 7,
            cr_m: op_code & 0xF,
            mrrc_op: (op_code >> 4) & 0xF,
            coproc: (op_code >> 8) & 0xF,
        })
    }

    /// Create a Thumb-2 `MRS` instruction (T1 encoding: `R` at bit 20, `Rd` at `[11:8]`).
    #[must_use]
    pub const fn create_mrs(inst_name: InstName, address: u64, op_code: u32) -> Self {
        Self::Mrs(OpCode32Mrs {
            base: base_t32(inst_name, address, op_code),
            r: ((op_code >> 20) & 1) != 0,
            rd: (op_code >> 8) & 0xF,
        })
    }

    /// Create a Thumb-2 `MSR (register)` instruction (T1 encoding: `R` at bit 20,
    /// `Rn` at `[19:16]`, `mask` at `[11:8]`).
    #[must_use]
    pub const fn create_msr_reg(inst_name: InstName, address: u64, op_code: u32) -> Self {
        let rn = (op_code >> 16) & 0xF;
        let mask = (op_code >> 8) & 0xF;
        if rn == PC_REG || mask == 0 {
            return Self::undefined(address, op_code);
        }
        Self::MsrReg(OpCode32MsrReg {
            base: base_t32(inst_name, address, op_code),
            r: ((op_code >> 20) & 1) != 0,
            mask,
            rd: 0,
            banked: false,
            rn,
        })
    }

    /// Instruction name.
    #[must_use]
    pub const fn inst_name(&self) -> InstName {
        self.base().inst_name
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

    /// Get the common base fields from any T32 variant.
    #[must_use]
    pub const fn base(&self) -> &OpCode32Base {
        match self {
            Self::Undefined(b) | Self::Base(b) => b,
            Self::Alu(v) => &v.base,
            Self::AluImm(v) => &v.alu.base,
            Self::AluImm12(v) => &v.alu.base,
            Self::AluMla(v) => &v.base,
            Self::AluReg(v) => &v.alu.base,
            Self::AluRsImm(v) => &v.alu.base,
            Self::AluUmull(v) => &v.base,
            Self::AluBf(v) => &v.base,
            Self::AluUx(v) => &v.alu_reg.alu.base,
            Self::ShiftReg(v) => &v.alu.base,
            Self::BImm20(v) => &v.base,
            Self::BImm24(v) => &v.base,
            Self::MemImm8(v) => &v.base,
            Self::MemImm12(v) => &v.base,
            Self::MemImm8D(v) => &v.base,
            Self::MemLdEx(v) => &v.base,
            Self::MemStEx(v) => &v.base,
            Self::MemMult(v) => &v.base,
            Self::MemRsImm(v) => &v.base,
            Self::MovImm16(v) => &v.alu.base,
            Self::Tb(v) => &v.base,
            Self::System(v) => &v.base,
            Self::Mrs(v) => &v.base,
            Self::MsrReg(v) => &v.base,
        }
    }

    /// Return the `set_flags` field if this is a T32 ALU-class opcode.
    #[must_use]
    pub const fn set_flags(&self) -> Option<bool> {
        match self {
            Self::Alu(v) => Some(v.set_flags),
            Self::AluImm(v) => Some(v.alu.set_flags),
            Self::AluImm12(v) => Some(v.alu.set_flags),
            Self::AluMla(v) => Some(v.set_flags),
            Self::AluReg(v) => Some(v.alu.set_flags),
            Self::AluRsImm(v) => Some(v.alu.set_flags),
            Self::AluUmull(v) => Some(v.set_flags),
            Self::AluUx(v) => Some(v.alu_reg.alu.set_flags),
            Self::ShiftReg(v) => Some(v.alu.set_flags),
            Self::MovImm16(v) => Some(v.alu.set_flags),
            _ => None,
        }
    }

    /// Return the `rn` source register if this is a T32 ALU-class opcode.
    #[must_use]
    pub const fn alu_rn(&self) -> Option<u32> {
        match self {
            Self::Alu(v) => Some(v.rn),
            Self::AluImm(v) => Some(v.alu.rn),
            Self::AluImm12(v) => Some(v.alu.rn),
            Self::AluMla(v) => Some(v.rn),
            Self::AluReg(v) => Some(v.alu.rn),
            Self::AluRsImm(v) => Some(v.alu.rn),
            Self::AluBf(v) => Some(v.rn),
            Self::AluUx(v) => Some(v.alu_reg.alu.rn),
            Self::ShiftReg(v) => Some(v.alu.rn),
            Self::MovImm16(v) => Some(v.alu.rn),
            _ => None,
        }
    }

    /// Return the `rd` destination register if this is a T32 ALU-class opcode.
    #[must_use]
    pub const fn alu_rd(&self) -> Option<u32> {
        match self {
            Self::Alu(v) => Some(v.rd),
            Self::AluImm(v) => Some(v.alu.rd),
            Self::AluImm12(v) => Some(v.alu.rd),
            Self::AluMla(v) => Some(v.rd),
            Self::AluReg(v) => Some(v.alu.rd),
            Self::AluRsImm(v) => Some(v.alu.rd),
            Self::AluBf(v) => Some(v.rd),
            Self::AluUx(v) => Some(v.alu_reg.alu.rd),
            Self::ShiftReg(v) => Some(v.alu.rd),
            Self::MovImm16(v) => Some(v.alu.rd),
            _ => None,
        }
    }

    /// Static target address if this is a direct branch immediate (`B`/`BL`/`BLX`).
    #[must_use]
    pub const fn direct_branch_target(&self) -> Option<u64> {
        match self {
            Self::BImm20(v) => Some(v.immediate as u64),
            Self::BImm24(v) => Some(v.immediate as u64),
            _ => None,
        }
    }

    /// Whether this T32 instruction can transfer control flow. Mirrors C# `Decoder.IsAarch32Branch`.
    #[must_use]
    pub const fn is_branch(&self) -> bool {
        if matches!(self, Self::BImm20(_) | Self::BImm24(_) | Self::Tb(_)) {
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
            Self::MemImm8(v) => (v.rt == PC_REG && v.is_load) || (v.rn == PC_REG && v.w_back),
            Self::MemImm12(v) => v.rt == PC_REG && v.is_load,
            Self::MemImm8D(v) => {
                ((v.rt == PC_REG || v.rt2 == PC_REG) && v.is_load) || (v.rn == PC_REG && v.w_back)
            }
            Self::MemLdEx(v) => v.rt == PC_REG || v.rt2 == PC_REG,
            Self::MemMult(v) => {
                let writes_pc = (v.register_mask & (1 << PC_REG)) != 0;
                (writes_pc && v.is_load) || (v.rn == PC_REG && v.post_offset != 0)
            }
            Self::MemRsImm(v) => v.rt == PC_REG && v.is_load,
            _ => false,
        }
    }

    /// Whether this T32 instruction is an unconditional control transfer.
    #[must_use]
    pub const fn is_unconditional_branch(&self) -> bool {
        self.is_branch() && matches!(self.base().cond, Condition::Al | Condition::Nv)
    }
}

// ---------------------------------------------------------------------------
// Alu (base for many T32 ALU types)
// ---------------------------------------------------------------------------

/// T32 ALU base with Rd, Rn, and `SetFlags`.
#[derive(Debug, Clone, Copy)]
pub struct OpCodeT32Alu {
    pub base: OpCode32Base,
    pub rd: u32,
    pub rn: u32,
    pub set_flags: bool,
}

impl OpCodeT32Alu {
    const fn decode(inst_name: InstName, address: u64, op_code: u32) -> Self {
        Self {
            base: base_t32(inst_name, address, op_code),
            rd: (op_code >> 8) & 0xF,
            rn: (op_code >> 16) & 0xF,
            set_flags: ((op_code >> 20) & 1) != 0,
        }
    }

    /// Create as `OpCodeT32::Alu`.
    #[must_use]
    pub const fn create(inst_name: InstName, address: u64, op_code: u32) -> OpCodeT32 {
        OpCodeT32::Alu(Self::decode(inst_name, address, op_code))
    }
}

// ---------------------------------------------------------------------------
// AluImm (modified immediate)
// ---------------------------------------------------------------------------

/// ALU with T32 modified immediate (complex encoding with factor table).
#[derive(Debug, Clone, Copy)]
pub struct OpCodeT32AluImm {
    pub alu: OpCodeT32Alu,
    pub immediate: i32,
    pub is_rotated: bool,
}

impl OpCodeT32AluImm {
    /// Create as `OpCodeT32::AluImm`.
    #[must_use]
    pub const fn create(inst_name: InstName, address: u64, op_code: u32) -> OpCodeT32 {
        let alu = OpCodeT32Alu::decode(inst_name, address, op_code);

        let imm8 = op_code & 0xFF;
        let imm3 = (op_code >> 12) & 7;
        let imm1 = (op_code >> 26) & 1;
        let imm12 = imm8 | (imm3 << 8) | (imm1 << 11);

        let (immediate, is_rotated) = if (imm12 >> 10) == 0 {
            let factor_idx = ((imm12 >> 8) & 3) as usize;
            let factor = FACTOR_TABLE[factor_idx];
            (imm8.wrapping_mul(factor) as i32, false)
        } else {
            let shift = imm12 >> 7;
            let val = bit_utils::rotate_right(0x80 | (imm12 & 0x7F) as u64, shift, 32);
            (val as i32, shift != 0)
        };

        OpCodeT32::AluImm(Self {
            alu,
            immediate,
            is_rotated,
        })
    }
}

// ---------------------------------------------------------------------------
// AluImm12 (plain 12-bit immediate)
// ---------------------------------------------------------------------------

/// ALU with 12-bit plain immediate.
#[derive(Debug, Clone, Copy)]
pub struct OpCodeT32AluImm12 {
    pub alu: OpCodeT32Alu,
    pub immediate: u32,
}

impl OpCodeT32AluImm12 {
    /// Is the immediate rotated (always false for plain 12-bit).
    #[must_use]
    pub const fn is_rotated(&self) -> bool {
        false
    }

    /// Create as `OpCodeT32::AluImm12`.
    #[must_use]
    pub const fn create(inst_name: InstName, address: u64, op_code: u32) -> OpCodeT32 {
        let alu = OpCodeT32Alu::decode(inst_name, address, op_code);
        let immediate = (op_code & 0xFF) | ((op_code >> 4) & 0x700) | ((op_code >> 15) & 0x800);

        OpCodeT32::AluImm12(Self { alu, immediate })
    }
}

// ---------------------------------------------------------------------------
// AluMla (multiply-accumulate)
// ---------------------------------------------------------------------------

/// T32 multiply-accumulate.
#[derive(Debug, Clone, Copy)]
pub struct OpCodeT32AluMla {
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

impl OpCodeT32AluMla {
    /// Create as `OpCodeT32::AluMla`.
    #[must_use]
    pub const fn create(inst_name: InstName, address: u64, op_code: u32) -> OpCodeT32 {
        OpCodeT32::AluMla(Self {
            base: base_t32(inst_name, address, op_code),
            rm: op_code & 0xF,
            rd: (op_code >> 8) & 0xF,
            ra: (op_code >> 12) & 0xF,
            rn: (op_code >> 16) & 0xF,
            r: (op_code & (1 << 4)) != 0,
            m_high: ((op_code >> 4) & 1) == 1,
            n_high: ((op_code >> 5) & 1) == 1,
            set_flags: false,
        })
    }
}

// ---------------------------------------------------------------------------
// AluReg
// ---------------------------------------------------------------------------

/// T32 ALU with register operand.
#[derive(Debug, Clone, Copy)]
pub struct OpCodeT32AluReg {
    pub alu: OpCodeT32Alu,
    pub rm: u32,
}

impl OpCodeT32AluReg {
    const fn decode(inst_name: InstName, address: u64, op_code: u32) -> Self {
        let mut alu = OpCodeT32Alu::decode(inst_name, address, op_code);
        // None of the T32 register-only data processing forms (CLZ, RBIT, REV*,
        // S/UXT*, parallel add/sub, SEL) update NZCV flags; bit 20 is part of
        // the opcode space instead.
        alu.set_flags = false;
        Self {
            alu,
            rm: op_code & 0xF,
        }
    }

    /// Create as `OpCodeT32::AluReg`.
    #[must_use]
    pub const fn create(inst_name: InstName, address: u64, op_code: u32) -> OpCodeT32 {
        OpCodeT32::AluReg(Self::decode(inst_name, address, op_code))
    }
}

// ---------------------------------------------------------------------------
// AluRsImm
// ---------------------------------------------------------------------------

/// T32 ALU with register shifted by immediate.
#[derive(Debug, Clone, Copy)]
pub struct OpCodeT32AluRsImm {
    pub alu: OpCodeT32Alu,
    pub rm: u32,
    pub immediate: u32,
    pub shift_type: ShiftType,
}

impl OpCodeT32AluRsImm {
    /// Create as `OpCodeT32::AluRsImm`.
    #[must_use]
    pub const fn create(inst_name: InstName, address: u64, op_code: u32) -> OpCodeT32 {
        let alu = OpCodeT32Alu::decode(inst_name, address, op_code);
        OpCodeT32::AluRsImm(Self {
            alu,
            rm: op_code & 0xF,
            immediate: ((op_code >> 6) & 3) | ((op_code >> 10) & 0x1C),
            shift_type: ShiftType::from_raw_truncate(((op_code >> 4) & 3) as u8),
        })
    }
}

// ---------------------------------------------------------------------------
// AluUmull
// ---------------------------------------------------------------------------

/// T32 unsigned/signed long multiply.
#[derive(Debug, Clone, Copy)]
pub struct OpCodeT32AluUmull {
    pub base: OpCode32Base,
    pub rd_lo: u32,
    pub rd_hi: u32,
    pub rn: u32,
    pub rm: u32,
    pub n_high: bool,
    pub m_high: bool,
    pub set_flags: bool,
}

impl OpCodeT32AluUmull {
    /// Create as `OpCodeT32::AluUmull`.
    #[must_use]
    pub const fn create(inst_name: InstName, address: u64, op_code: u32) -> OpCodeT32 {
        OpCodeT32::AluUmull(Self {
            base: base_t32(inst_name, address, op_code),
            rm: op_code & 0xF,
            rd_hi: (op_code >> 8) & 0xF,
            rd_lo: (op_code >> 12) & 0xF,
            rn: (op_code >> 16) & 0xF,
            m_high: ((op_code >> 4) & 1) == 1,
            n_high: ((op_code >> 5) & 1) == 1,
            set_flags: false,
        })
    }
}

// ---------------------------------------------------------------------------
// AluBf (bitfield)
// ---------------------------------------------------------------------------

/// T32 bitfield insert/extract.
#[derive(Debug, Clone, Copy)]
pub struct OpCodeT32AluBf {
    pub base: OpCode32Base,
    pub rd: u32,
    pub rn: u32,
    pub msb: u32,
    pub lsb: u32,
}

impl OpCodeT32AluBf {
    /// Create as `OpCodeT32::AluBf`.
    #[must_use]
    pub const fn create(inst_name: InstName, address: u64, op_code: u32) -> OpCodeT32 {
        OpCodeT32::AluBf(Self {
            base: base_t32(inst_name, address, op_code),
            rd: (op_code >> 8) & 0xF,
            rn: (op_code >> 16) & 0xF,
            msb: op_code & 0x1F,
            lsb: ((op_code >> 6) & 0x3) | ((op_code >> 10) & 0x1C),
        })
    }
}

// ---------------------------------------------------------------------------
// AluUx (extend with rotate)
// ---------------------------------------------------------------------------

/// T32 byte/halfword extend with optional rotation.
#[derive(Debug, Clone, Copy)]
pub struct OpCodeT32AluUx {
    pub alu_reg: OpCodeT32AluReg,
    pub rotate: u32,
}

impl OpCodeT32AluUx {
    /// Rotation in bits (rotate * 8).
    #[must_use]
    pub const fn rotate_bits(&self) -> u32 {
        self.rotate * 8
    }

    /// Whether this is an add variant (Rn != PC).
    #[must_use]
    pub const fn add(&self) -> bool {
        self.alu_reg.alu.rn != PC_REG
    }

    /// Create as `OpCodeT32::AluUx`.
    #[must_use]
    pub const fn create(inst_name: InstName, address: u64, op_code: u32) -> OpCodeT32 {
        OpCodeT32::AluUx(Self {
            alu_reg: OpCodeT32AluReg::decode(inst_name, address, op_code),
            rotate: (op_code >> 4) & 0x3,
        })
    }
}

// ---------------------------------------------------------------------------
// ShiftReg
// ---------------------------------------------------------------------------

/// T32 shift by register.
#[derive(Debug, Clone, Copy)]
pub struct OpCodeT32ShiftReg {
    pub alu: OpCodeT32Alu,
    pub rs: u32,
    pub shift_type: ShiftType,
}

impl OpCodeT32ShiftReg {
    /// Rm (alias for Rn in this encoding).
    #[must_use]
    pub const fn rm(&self) -> u32 {
        self.alu.rn
    }

    /// Create as `OpCodeT32::ShiftReg`.
    #[must_use]
    pub const fn create(inst_name: InstName, address: u64, op_code: u32) -> OpCodeT32 {
        let alu = OpCodeT32Alu::decode(inst_name, address, op_code);
        OpCodeT32::ShiftReg(Self {
            alu,
            rs: op_code & 0xF,
            shift_type: ShiftType::from_raw_truncate(((op_code >> 21) & 3) as u8),
        })
    }
}

// ---------------------------------------------------------------------------
// BImm20
// ---------------------------------------------------------------------------

/// Conditional branch with 20-bit signed immediate.
#[derive(Debug, Clone, Copy)]
pub struct OpCodeT32BImm20 {
    pub base: OpCode32Base,
    pub immediate: i64,
}

impl OpCodeT32BImm20 {
    /// Create as `OpCodeT32::BImm20`.
    ///
    /// Note: This overrides the base condition with bits `[25:22]`.
    #[must_use]
    pub const fn create(inst_name: InstName, address: u64, op_code: u32) -> OpCodeT32 {
        let mut base = base_t32(inst_name, address, op_code);
        let pc = base.get_pc();

        let imm11 = op_code & 0x7FF;
        let j2 = (op_code >> 11) & 1;
        let j1 = (op_code >> 13) & 1;
        let imm6 = (op_code >> 16) & 0x3F;
        let s = (op_code >> 26) & 1;

        let imm32 = imm11 | (imm6 << 11) | (j1 << 17) | (j2 << 18) | (s << 19);
        // Sign-extend 20-bit signed halfword offset (`s` is bit 19) and shift left by 1.
        let imm32 = ((imm32 as i32) << 12) >> 11;

        base.cond = Condition::from_raw_truncate(((op_code >> 22) & 0xF) as u8);

        OpCodeT32::BImm20(Self {
            base,
            immediate: pc as i64 + imm32 as i64,
        })
    }
}

// ---------------------------------------------------------------------------
// BImm24
// ---------------------------------------------------------------------------

/// Branch with 24-bit signed immediate (B/BL/BLX).
#[derive(Debug, Clone, Copy)]
pub struct OpCodeT32BImm24 {
    pub base: OpCode32Base,
    pub immediate: i64,
}

impl OpCodeT32BImm24 {
    /// Create as `OpCodeT32::BImm24`.
    #[must_use]
    pub const fn create(inst_name: InstName, address: u64, op_code: u32) -> OpCodeT32 {
        let base = base_t32(inst_name, address, op_code);
        let mut pc = base.get_pc();

        if matches!(inst_name, InstName::Blx) {
            pc &= !3;
        }

        let imm11 = op_code & 0x7FF;
        let j2 = (op_code >> 11) & 1;
        let j1 = (op_code >> 13) & 1;
        let imm10 = (op_code >> 16) & 0x3FF;
        let s = (op_code >> 26) & 1;

        let i1 = j1 ^ s ^ 1;
        let i2 = j2 ^ s ^ 1;

        let imm32 = imm11 | (imm10 << 11) | (i2 << 21) | (i1 << 22) | (s << 23);
        let imm32 = ((imm32 as i32) << 8) >> 7;

        OpCodeT32::BImm24(Self {
            base,
            immediate: pc as i64 + imm32 as i64,
        })
    }
}

// ---------------------------------------------------------------------------
// MemImm8
// ---------------------------------------------------------------------------

/// T32 memory with 8-bit immediate offset.
#[derive(Debug, Clone, Copy)]
pub struct OpCodeT32MemImm8 {
    pub base: OpCode32Base,
    pub rt: u32,
    pub rn: u32,
    pub immediate: i32,
    pub index: bool,
    pub add: bool,
    pub w_back: bool,
    pub is_load: bool,
}

impl OpCodeT32MemImm8 {
    /// Create as `OpCodeT32::MemImm8`.
    #[must_use]
    pub const fn create(inst_name: InstName, address: u64, op_code: u32) -> OpCodeT32 {
        OpCodeT32::MemImm8(Self {
            base: base_t32(inst_name, address, op_code),
            rt: (op_code >> 12) & 0xF,
            rn: (op_code >> 16) & 0xF,
            index: ((op_code >> 10) & 1) != 0,
            add: ((op_code >> 9) & 1) != 0,
            w_back: ((op_code >> 8) & 1) != 0,
            immediate: (op_code & 0xFF) as i32,
            is_load: ((op_code >> 20) & 1) != 0,
        })
    }
}

// ---------------------------------------------------------------------------
// MemImm12
// ---------------------------------------------------------------------------

/// T32 memory with 12-bit immediate offset.
#[derive(Debug, Clone, Copy)]
pub struct OpCodeT32MemImm12 {
    pub base: OpCode32Base,
    pub rt: u32,
    pub rn: u32,
    pub immediate: i32,
    pub is_load: bool,
}

impl OpCodeT32MemImm12 {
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

    /// Add (`U` bit 23: `true` for standard imm12 and positive literals, `false`
    /// for negative PC-relative literal loads with `Rn == PC, U == 0`).
    #[must_use]
    pub const fn add(&self) -> bool {
        ((self.base.raw_op_code >> 23) & 1) != 0
    }

    /// Create as `OpCodeT32::MemImm12`.
    #[must_use]
    pub const fn create(inst_name: InstName, address: u64, op_code: u32) -> OpCodeT32 {
        OpCodeT32::MemImm12(Self {
            base: base_t32(inst_name, address, op_code),
            rt: (op_code >> 12) & 0xF,
            rn: (op_code >> 16) & 0xF,
            immediate: (op_code & 0xFFF) as i32,
            is_load: ((op_code >> 20) & 1) != 0,
        })
    }
}

// ---------------------------------------------------------------------------
// MemImm8D (double-word)
// ---------------------------------------------------------------------------

/// T32 memory with 8-bit immediate offset (double-word LDRD/STRD).
#[derive(Debug, Clone, Copy)]
pub struct OpCodeT32MemImm8D {
    pub base: OpCode32Base,
    pub rt: u32,
    pub rt2: u32,
    pub rn: u32,
    pub immediate: i32,
    pub index: bool,
    pub add: bool,
    pub w_back: bool,
    pub is_load: bool,
}

impl OpCodeT32MemImm8D {
    /// Create as `OpCodeT32::MemImm8D`.
    #[must_use]
    pub const fn create(inst_name: InstName, address: u64, op_code: u32) -> OpCodeT32 {
        OpCodeT32::MemImm8D(Self {
            base: base_t32(inst_name, address, op_code),
            rt2: (op_code >> 8) & 0xF,
            rt: (op_code >> 12) & 0xF,
            rn: (op_code >> 16) & 0xF,
            index: ((op_code >> 24) & 1) != 0,
            add: ((op_code >> 23) & 1) != 0,
            w_back: ((op_code >> 21) & 1) != 0,
            immediate: ((op_code & 0xFF) << 2) as i32,
            is_load: ((op_code >> 20) & 1) != 0,
        })
    }
}

// ---------------------------------------------------------------------------
// MemLdEx (load exclusive)
// ---------------------------------------------------------------------------

/// T32 load exclusive.
#[derive(Debug, Clone, Copy)]
pub struct OpCodeT32MemLdEx {
    pub base: OpCode32Base,
    pub rt: u32,
    pub rt2: u32,
    pub rn: u32,
    pub immediate: i32,
}

impl OpCodeT32MemLdEx {
    /// Rd (always 0 for load exclusive).
    #[must_use]
    pub const fn rd(&self) -> u32 {
        0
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

    /// Indexed (`true` when `LDREX` carries an `imm8 << 2` offset).
    #[must_use]
    pub const fn index(&self) -> bool {
        self.immediate != 0
    }

    /// Add (`true` when `LDREX` carries a positive `imm8 << 2` offset).
    #[must_use]
    pub const fn add(&self) -> bool {
        self.immediate != 0
    }

    /// Immediate byte offset (`imm8 << 2` for T32 `LDREX`, `0` for `LDREXB/H/D`/`LDA*`).
    #[must_use]
    pub const fn immediate(&self) -> i32 {
        self.immediate
    }

    /// Create as `OpCodeT32::MemLdEx`.
    #[must_use]
    pub const fn create(inst_name: InstName, address: u64, op_code: u32) -> OpCodeT32 {
        let is_word_ldrex = matches!(inst_name, InstName::Ldrex);
        OpCodeT32::MemLdEx(Self {
            base: base_t32(inst_name, address, op_code),
            rt2: if is_word_ldrex {
                0
            } else {
                (op_code >> 8) & 0xF
            },
            rt: (op_code >> 12) & 0xF,
            rn: (op_code >> 16) & 0xF,
            immediate: if is_word_ldrex {
                ((op_code & 0xFF) << 2) as i32
            } else {
                0
            },
        })
    }
}

// ---------------------------------------------------------------------------
// MemStEx (store exclusive)
// ---------------------------------------------------------------------------

/// T32 store exclusive.
#[derive(Debug, Clone, Copy)]
pub struct OpCodeT32MemStEx {
    pub base: OpCode32Base,
    pub rd: u32,
    pub rt: u32,
    pub rt2: u32,
    pub rn: u32,
    pub immediate: i32,
}

impl OpCodeT32MemStEx {
    /// Write-back (always false).
    #[must_use]
    pub const fn w_back(&self) -> bool {
        false
    }

    /// Is load (always false).
    #[must_use]
    pub const fn is_load(&self) -> bool {
        false
    }

    /// Indexed (`true` when `STREX` carries an `imm8 << 2` offset).
    #[must_use]
    pub const fn index(&self) -> bool {
        self.immediate != 0
    }

    /// Add (`true` when `STREX` carries a positive `imm8 << 2` offset).
    #[must_use]
    pub const fn add(&self) -> bool {
        self.immediate != 0
    }

    /// Immediate byte offset (`imm8 << 2` for T32 `STREX`, `0` for `STREXB/H/D`/`STL*`).
    #[must_use]
    pub const fn immediate(&self) -> i32 {
        self.immediate
    }

    /// Create as `OpCodeT32::MemStEx`.
    #[must_use]
    pub const fn create(inst_name: InstName, address: u64, op_code: u32) -> OpCodeT32 {
        let is_word_strex = matches!(inst_name, InstName::Strex);
        OpCodeT32::MemStEx(Self {
            base: base_t32(inst_name, address, op_code),
            // T32 `STREX` encodes status register `Rd` in bits [11:8] and `imm8`
            // in bits [7:0]; `STREXB/H/D` and `STLEX*` encode `Rd` in bits [3:0].
            rd: if is_word_strex {
                (op_code >> 8) & 0xF
            } else {
                op_code & 0xF
            },
            rt2: if is_word_strex {
                0
            } else {
                (op_code >> 8) & 0xF
            },
            rt: (op_code >> 12) & 0xF,
            rn: (op_code >> 16) & 0xF,
            immediate: if is_word_strex {
                ((op_code & 0xFF) << 2) as i32
            } else {
                0
            },
        })
    }
}

// ---------------------------------------------------------------------------
// MemMult (load/store multiple)
// ---------------------------------------------------------------------------

/// T32 load/store multiple.
#[derive(Debug, Clone, Copy)]
pub struct OpCodeT32MemMult {
    pub base: OpCode32Base,
    pub rn: u32,
    pub register_mask: u32,
    pub offset: i32,
    pub post_offset: i32,
    pub is_load: bool,
}

impl OpCodeT32MemMult {
    /// Create as `OpCodeT32::MemMult`.
    #[must_use]
    pub const fn create(inst_name: InstName, address: u64, op_code: u32) -> OpCodeT32 {
        let is_load = (op_code & (1 << 20)) != 0;
        let w = (op_code & (1 << 21)) != 0;
        let u = (op_code & (1 << 23)) != 0;
        let p = (op_code & (1 << 24)) != 0;

        let register_mask = op_code & 0xFFFF;
        let regs_size = (register_mask.count_ones() * 4) as i32;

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

        OpCodeT32::MemMult(Self {
            base: base_t32(inst_name, address, op_code),
            rn: (op_code >> 16) & 0xF,
            register_mask,
            offset,
            post_offset,
            is_load,
        })
    }
}

// ---------------------------------------------------------------------------
// MemRsImm
// ---------------------------------------------------------------------------

/// T32 memory with register shifted by immediate (LSL only).
#[derive(Debug, Clone, Copy)]
pub struct OpCodeT32MemRsImm {
    pub base: OpCode32Base,
    pub rt: u32,
    pub rn: u32,
    pub rm: u32,
    pub immediate: u32,
    pub is_load: bool,
}

impl OpCodeT32MemRsImm {
    /// Shift type (always LSL for T32).
    #[must_use]
    pub const fn shift_type(&self) -> ShiftType {
        ShiftType::Lsl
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

    /// Add (always `true` for T32 register-indexed `[Rn, Rm, LSL #imm2]` loads/stores).
    #[must_use]
    pub const fn add(&self) -> bool {
        true
    }

    /// Create as `OpCodeT32::MemRsImm`.
    #[must_use]
    pub const fn create(inst_name: InstName, address: u64, op_code: u32) -> OpCodeT32 {
        OpCodeT32::MemRsImm(Self {
            base: base_t32(inst_name, address, op_code),
            rm: op_code & 0xF,
            rt: (op_code >> 12) & 0xF,
            rn: (op_code >> 16) & 0xF,
            is_load: (op_code & (1 << 20)) != 0,
            immediate: (op_code >> 4) & 3,
        })
    }
}

// ---------------------------------------------------------------------------
// MovImm16
// ---------------------------------------------------------------------------

/// T32 move 16-bit immediate (MOVW/MOVT).
#[derive(Debug, Clone, Copy)]
pub struct OpCodeT32MovImm16 {
    pub alu: OpCodeT32Alu,
    pub immediate: u32,
}

impl OpCodeT32MovImm16 {
    /// Create as `OpCodeT32::MovImm16`.
    #[must_use]
    pub const fn create(inst_name: InstName, address: u64, op_code: u32) -> OpCodeT32 {
        let alu = OpCodeT32Alu::decode(inst_name, address, op_code);
        let immediate = (op_code & 0xFF)
            | ((op_code >> 4) & 0x700)
            | ((op_code >> 15) & 0x800)
            | ((op_code >> 4) & 0xF000);

        OpCodeT32::MovImm16(Self { alu, immediate })
    }
}

// ---------------------------------------------------------------------------
// Tb (table branch)
// ---------------------------------------------------------------------------

/// T32 table branch (TBB/TBH).
#[derive(Debug, Clone, Copy)]
pub struct OpCodeT32Tb {
    pub base: OpCode32Base,
    pub rm: u32,
    pub rn: u32,
}

impl OpCodeT32Tb {
    /// Create as `OpCodeT32::Tb`.
    #[must_use]
    pub const fn create(inst_name: InstName, address: u64, op_code: u32) -> OpCodeT32 {
        OpCodeT32::Tb(Self {
            base: base_t32(inst_name, address, op_code),
            rm: op_code & 0xF,
            rn: (op_code >> 16) & 0xF,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn t32_mem_rs_imm_always_adds_offset() {
        // LDR.W R0, [R1, R2, LSL #2]: bit 23 is 0 in encoding, must still add.
        let op = OpCodeT32MemRsImm::create(InstName::Ldr, 0x1000, 0xF851_0022);
        let OpCodeT32::MemRsImm(mem) = op else {
            panic!("expected MemRsImm");
        };
        assert!(mem.add());
        assert_eq!(mem.rn, 1);
        assert_eq!(mem.rm, 2);
        assert_eq!(mem.immediate, 2);
    }

    #[test]
    fn t32_mem_imm12_respects_u_bit_for_pc_literals() {
        // LDR.W R0, [PC, #-4]: U=0 (bit 23 clear).
        let neg = OpCodeT32MemImm12::create(InstName::Ldr, 0x1000, 0xF85F_0004);
        let OpCodeT32::MemImm12(neg_mem) = neg else {
            panic!("expected MemImm12");
        };
        assert!(!neg_mem.add());

        // LDR.W R0, [PC, #+4]: U=1 (bit 23 set).
        let pos = OpCodeT32MemImm12::create(InstName::Ldr, 0x1000, 0xF8DF_0004);
        let OpCodeT32::MemImm12(pos_mem) = pos else {
            panic!("expected MemImm12");
        };
        assert!(pos_mem.add());
    }

    #[test]
    fn t32_b_imm20_preserves_sign_bit_for_large_negative_branch() {
        // BNE.W #-524288 (0xFFF8_0000): S=1 (bit 26), J2=0 (bit 11), J1=0 (bit 13),
        // imm6=0, imm11=0 -> signed 20-bit imm = -524288 halfwords = -1048576 bytes.
        // PC = 0x200000 + 4 = 0x200004 -> target = 0x100004.
        let word = (1u32 << 26) | (1u32 << 22); // cond=NE, S=1, J1=0, J2=0, imm6=0, imm11=0
        let op = OpCodeT32BImm20::create(InstName::B, 0x0020_0000, word);
        let OpCodeT32::BImm20(b) = op else {
            panic!("expected BImm20");
        };
        assert_eq!(b.immediate, 0x0020_0004 - 0x0010_0000);
    }
}
