// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! ARM64 instruction opcode types.
//!
//! In the C# codebase, each opcode type is a separate class in an inheritance
//! hierarchy. In Rust, we model this as a flat enum ([`OpCode`]) with
//! variant-specific data structs. Common fields (address, raw opcode,
//! instruction name, register size) live in [`OpCodeBase`].

#![allow(clippy::similar_names)]
// rd/rn/rm/rs/rt are conventional ARM names
// Bit manipulation on instruction words inherently requires wrapping casts.
#![allow(clippy::cast_possible_wrap)]
#![allow(clippy::cast_sign_loss)]
#![allow(clippy::cast_possible_truncation)]

use super::condition::Condition;
use super::data_op::DataOp;
use super::decoder_helper;
use super::inst_name::InstName;
use super::int_type::IntType;
use super::register_size::RegisterSize;
use super::shift_type::ShiftType;

// ---------------------------------------------------------------------------
// Common base
// ---------------------------------------------------------------------------

/// Fields common to every decoded instruction.
#[derive(Debug, Clone, Copy)]
pub struct OpCodeBase {
    /// Virtual address of the instruction.
    pub address: u64,
    /// Raw 32-bit instruction word.
    pub raw_op_code: u32,
    /// Decoded instruction mnemonic.
    pub inst_name: InstName,
    /// Operand register size.
    pub register_size: RegisterSize,
}

/// Zero register index (31 = XZR/WZR in `AArch64`).
pub const ZR: u32 = 31;

// ---------------------------------------------------------------------------
// Helper to build the base
// ---------------------------------------------------------------------------

const fn base(inst_name: InstName, address: u64, op_code: u32) -> OpCodeBase {
    OpCodeBase {
        address,
        raw_op_code: op_code,
        inst_name,
        register_size: RegisterSize::Int64,
    }
}

const fn base_sized(inst_name: InstName, address: u64, op_code: u32) -> OpCodeBase {
    let register_size = if (op_code >> 31) != 0 {
        RegisterSize::Int64
    } else {
        RegisterSize::Int32
    };
    OpCodeBase {
        address,
        raw_op_code: op_code,
        inst_name,
        register_size,
    }
}

// ---------------------------------------------------------------------------
// The main OpCode enum -- one variant per A64 opcode class
// ---------------------------------------------------------------------------

/// Decoded `AArch64` instruction.
#[derive(Debug, Clone, Copy)]
pub enum OpCode {
    /// Undefined or unrecognised instruction.
    Undefined(OpCodeBase),

    // -- ALU --
    /// ALU base (Rd, Rn, `DataOp`). CLS, CLZ, RBIT, REV* etc.
    Alu(OpCodeAlu),
    /// ALU with 12-bit immediate (add/sub) or logical bitmask immediate.
    AluImm(OpCodeAluImm),
    /// ALU with shifted register (Rm, shift type, shift amount).
    AluRs(OpCodeAluRs),
    /// ALU with extended register (Rm, extend type, shift).
    AluRx(OpCodeAluRx),
    /// ALU binary (Rd, Rn, Rm) -- CRC32 etc.
    AluBinary(OpCodeAluBinary),

    // -- Address --
    /// ADR / ADRP.
    Adr(OpCodeAdr),

    // -- Bitfield --
    /// BFM / SBFM / UBFM.
    Bfm(OpCodeBfm),

    // -- Branch --
    /// Branch immediate base (placeholder, used by subvariants).
    BImm(OpCodeBImm),
    /// Unconditional branch (B, BL).
    BImmAl(OpCodeBImmAl),
    /// Conditional branch (B.cond).
    BImmCond(OpCodeBImmCond),
    /// Compare-and-branch (CBZ, CBNZ).
    BImmCmp(OpCodeBImmCmp),
    /// Test-and-branch (TBZ, TBNZ).
    BImmTest(OpCodeBImmTest),
    /// Register branch (BR, BLR, RET).
    BReg(OpCodeBReg),

    // -- Conditional --
    /// Conditional compare base (CCMN, CCMP).
    Ccmp(OpCodeCcmp),
    /// Conditional compare with immediate.
    CcmpImm(OpCodeCcmpImm),
    /// Conditional compare with register.
    CcmpReg(OpCodeCcmpReg),
    /// Conditional select (CSEL, CSINC, CSINV, CSNEG).
    Csel(OpCodeCsel),

    // -- Exception --
    /// SVC / HVC / SMC / BRK.
    Exception(OpCodeException),

    // -- Move --
    /// MOVZ / MOVN / MOVK.
    Mov(OpCodeMov),

    // -- Multiply --
    /// MADD / MSUB / SMADDL / SMSUBL / UMADDL / UMSUBL.
    Mul(OpCodeMul),

    // -- System --
    /// MRS / MSR / SYS / DMB / DSB / ISB / CLREX / HINT etc.
    System(OpCodeSystem),

    // -- Memory --
    /// Memory base (placeholder).
    Mem(OpCodeMem),
    /// Memory with immediate offset.
    MemImm(OpCodeMemImm),
    /// Memory with register offset.
    MemReg(OpCodeMemReg),
    /// Exclusive load/store.
    MemEx(OpCodeMemEx),
    /// Literal load (PC-relative).
    MemLit(OpCodeMemLit),
    /// Load/store pair.
    MemPair(OpCodeMemPair),

    // -- SIMD --
    /// SIMD base register operation.
    Simd(OpCodeSimd),
    /// SIMD conversion.
    SimdCvt(OpCodeSimdCvt),
    /// SIMD extract.
    SimdExt(OpCodeSimdExt),
    /// SIMD floating-point conditional compare.
    SimdFcond(OpCodeSimdFcond),
    /// SIMD floating-point move (to/from GP).
    SimdFmov(OpCodeSimdFmov),
    /// SIMD immediate.
    SimdImm(OpCodeSimdImm),
    /// SIMD insert element.
    SimdIns(OpCodeSimdIns),
    /// SIMD memory with immediate offset.
    SimdMemImm(OpCodeSimdMemImm),
    /// SIMD literal load.
    SimdMemLit(OpCodeSimdMemLit),
    /// SIMD multi-structure load/store.
    SimdMemMs(OpCodeSimdMemMs),
    /// SIMD memory pair load/store.
    SimdMemPair(OpCodeSimdMemPair),
    /// SIMD memory with register offset.
    SimdMemReg(OpCodeSimdMemReg),
    /// SIMD single-structure load/store.
    SimdMemSs(OpCodeSimdMemSs),
    /// SIMD register-register operation.
    SimdReg(OpCodeSimdReg),
    /// SIMD register-element operation.
    SimdRegElem(OpCodeSimdRegElem),
    /// SIMD register-element floating-point.
    SimdRegElemF(OpCodeSimdRegElemF),
    /// SIMD shift with immediate.
    SimdShImm(OpCodeSimdShImm),
    /// SIMD table lookup.
    SimdTbl(OpCodeSimdTbl),
}

impl OpCode {
    /// Get the common base fields.
    #[must_use]
    pub const fn base(&self) -> &OpCodeBase {
        match self {
            Self::Undefined(b) => b,
            Self::Alu(v) => &v.base,
            Self::AluImm(v) => &v.alu.base,
            Self::AluRs(v) => &v.alu.base,
            Self::AluRx(v) => &v.alu.base,
            Self::AluBinary(v) => &v.alu.base,
            Self::Adr(v) => &v.base,
            Self::Bfm(v) => &v.base,
            Self::BImm(v) => &v.base,
            Self::BImmAl(v) => &v.bimm.base,
            Self::BImmCond(v) => &v.bimm.base,
            Self::BImmCmp(v) => &v.bimm.base,
            Self::BImmTest(v) => &v.bimm.base,
            Self::BReg(v) => &v.base,
            Self::Ccmp(v) => &v.alu.base,
            Self::CcmpImm(v) => &v.ccmp.alu.base,
            Self::CcmpReg(v) => &v.ccmp.alu.base,
            Self::Csel(v) => &v.base,
            Self::Exception(v) => &v.base,
            Self::Mov(v) => &v.base,
            Self::Mul(v) => &v.alu.base,
            Self::System(v) => &v.base,
            Self::Mem(v) => &v.base,
            Self::MemImm(v) => &v.mem.base,
            Self::MemReg(v) => &v.mem.base,
            Self::MemEx(v) => &v.mem.base,
            Self::MemLit(v) => &v.base,
            Self::MemPair(v) => &v.mem.base,
            Self::Simd(v) => &v.base,
            Self::SimdCvt(v) => &v.simd.base,
            Self::SimdExt(v) => &v.simd.base,
            Self::SimdFcond(v) => &v.simd.base,
            Self::SimdFmov(v) => &v.simd.base,
            Self::SimdImm(v) => &v.simd.base,
            Self::SimdIns(v) => &v.simd.base,
            Self::SimdMemImm(v) => &v.mem.base,
            Self::SimdMemLit(v) => &v.base,
            Self::SimdMemMs(v) => &v.simd.base,
            Self::SimdMemPair(v) => &v.mem.base,
            Self::SimdMemReg(v) => &v.mem.base,
            Self::SimdMemSs(v) => &v.simd.base,
            Self::SimdReg(v) => &v.simd.base,
            Self::SimdRegElem(v) => &v.simd.base,
            Self::SimdRegElemF(v) => &v.simd.base,
            Self::SimdShImm(v) => &v.simd.base,
            Self::SimdTbl(v) => &v.simd.base,
        }
    }

    /// Virtual address of this instruction.
    #[must_use]
    pub const fn address(&self) -> u64 {
        self.base().address
    }

    /// Raw 32-bit instruction word.
    #[must_use]
    pub const fn raw_op_code(&self) -> u32 {
        self.base().raw_op_code
    }

    /// Decoded instruction name.
    #[must_use]
    pub const fn inst_name(&self) -> InstName {
        self.base().inst_name
    }

    /// Register size.
    #[must_use]
    pub const fn register_size(&self) -> RegisterSize {
        self.base().register_size
    }

    /// Mark this instruction as undefined.
    pub const fn set_undefined(&mut self) {
        match self {
            Self::Undefined(b) => b.inst_name = InstName::Und,
            Self::Alu(v) => v.base.inst_name = InstName::Und,
            Self::AluImm(v) => v.alu.base.inst_name = InstName::Und,
            Self::AluRs(v) => v.alu.base.inst_name = InstName::Und,
            Self::AluRx(v) => v.alu.base.inst_name = InstName::Und,
            Self::AluBinary(v) => v.alu.base.inst_name = InstName::Und,
            Self::Adr(v) => v.base.inst_name = InstName::Und,
            Self::Bfm(v) => v.base.inst_name = InstName::Und,
            Self::BImm(v) => v.base.inst_name = InstName::Und,
            Self::BImmAl(v) => v.bimm.base.inst_name = InstName::Und,
            Self::BImmCond(v) => v.bimm.base.inst_name = InstName::Und,
            Self::BImmCmp(v) => v.bimm.base.inst_name = InstName::Und,
            Self::BImmTest(v) => v.bimm.base.inst_name = InstName::Und,
            Self::BReg(v) => v.base.inst_name = InstName::Und,
            Self::Ccmp(v) => v.alu.base.inst_name = InstName::Und,
            Self::CcmpImm(v) => v.ccmp.alu.base.inst_name = InstName::Und,
            Self::CcmpReg(v) => v.ccmp.alu.base.inst_name = InstName::Und,
            Self::Csel(v) => v.base.inst_name = InstName::Und,
            Self::Exception(v) => v.base.inst_name = InstName::Und,
            Self::Mov(v) => v.base.inst_name = InstName::Und,
            Self::Mul(v) => v.alu.base.inst_name = InstName::Und,
            Self::System(v) => v.base.inst_name = InstName::Und,
            Self::Mem(v) => v.base.inst_name = InstName::Und,
            Self::MemImm(v) => v.mem.base.inst_name = InstName::Und,
            Self::MemReg(v) => v.mem.base.inst_name = InstName::Und,
            Self::MemEx(v) => v.mem.base.inst_name = InstName::Und,
            Self::MemLit(v) => v.base.inst_name = InstName::Und,
            Self::MemPair(v) => v.mem.base.inst_name = InstName::Und,
            Self::Simd(v) => v.base.inst_name = InstName::Und,
            Self::SimdCvt(v) => v.simd.base.inst_name = InstName::Und,
            Self::SimdExt(v) => v.simd.base.inst_name = InstName::Und,
            Self::SimdFcond(v) => v.simd.base.inst_name = InstName::Und,
            Self::SimdFmov(v) => v.simd.base.inst_name = InstName::Und,
            Self::SimdImm(v) => v.simd.base.inst_name = InstName::Und,
            Self::SimdIns(v) => v.simd.base.inst_name = InstName::Und,
            Self::SimdMemImm(v) => v.mem.base.inst_name = InstName::Und,
            Self::SimdMemLit(v) => v.base.inst_name = InstName::Und,
            Self::SimdMemMs(v) => v.simd.base.inst_name = InstName::Und,
            Self::SimdMemPair(v) => v.mem.base.inst_name = InstName::Und,
            Self::SimdMemReg(v) => v.mem.base.inst_name = InstName::Und,
            Self::SimdMemSs(v) => v.simd.base.inst_name = InstName::Und,
            Self::SimdReg(v) => v.simd.base.inst_name = InstName::Und,
            Self::SimdRegElem(v) => v.simd.base.inst_name = InstName::Und,
            Self::SimdRegElemF(v) => v.simd.base.inst_name = InstName::Und,
            Self::SimdShImm(v) => v.simd.base.inst_name = InstName::Und,
            Self::SimdTbl(v) => v.simd.base.inst_name = InstName::Und,
        }
    }

    /// Whether the operand size is 32-bit.
    #[must_use]
    pub const fn is_32bit(&self) -> bool {
        matches!(self.register_size(), RegisterSize::Int32)
    }

    /// Extract the immediate value, if this is an ALU-immediate instruction.
    #[must_use]
    pub const fn immediate_value(&self) -> Option<i64> {
        match self {
            Self::AluImm(v) => Some(v.immediate),
            Self::CcmpImm(v) => Some(v.ccmp.rm_imm as i64),
            _ => None,
        }
    }

    /// Get the ALU `Rd` field from any ALU-class opcode.
    ///
    /// # Panics
    ///
    /// Panics if the opcode is not an ALU variant.
    #[must_use]
    pub const fn alu_rd(&self) -> u32 {
        match self {
            Self::Alu(v) => v.rd,
            Self::AluImm(v) => v.alu.rd,
            Self::AluRs(v) => v.alu.rd,
            Self::AluRx(v) => v.alu.rd,
            Self::AluBinary(v) => v.alu.rd,
            Self::Ccmp(v) => v.alu.rd,
            Self::CcmpImm(v) => v.ccmp.alu.rd,
            Self::CcmpReg(v) => v.ccmp.alu.rd,
            Self::Mul(v) => v.alu.rd,
            _ => panic!("alu_rd: not an ALU opcode"),
        }
    }

    /// Get the ALU `Rn` field from any ALU-class opcode.
    ///
    /// # Panics
    ///
    /// Panics if the opcode is not an ALU variant.
    #[must_use]
    pub const fn alu_rn(&self) -> u32 {
        match self {
            Self::Alu(v) => v.rn,
            Self::AluImm(v) => v.alu.rn,
            Self::AluRs(v) => v.alu.rn,
            Self::AluRx(v) => v.alu.rn,
            Self::AluBinary(v) => v.alu.rn,
            Self::Ccmp(v) => v.alu.rn,
            Self::CcmpImm(v) => v.ccmp.alu.rn,
            Self::CcmpReg(v) => v.ccmp.alu.rn,
            Self::Mul(v) => v.alu.rn,
            _ => panic!("alu_rn: not an ALU opcode"),
        }
    }

    /// Get the `Rm` field from shifted/extended-register ALU opcodes.
    ///
    /// # Panics
    ///
    /// Panics if the opcode is not a shifted or extended register variant.
    #[must_use]
    pub const fn alu_rm(&self) -> u32 {
        match self {
            Self::AluRs(v) => v.rm,
            Self::AluRx(v) => v.rm,
            Self::AluBinary(v) => v.rm,
            Self::CcmpReg(v) => v.ccmp.alu.rd, // CcmpReg uses Rm field
            _ => panic!("alu_rm: not a shifted/extended register opcode"),
        }
    }

    /// Get the shift amount from ALU-Rs opcodes.
    ///
    /// # Panics
    ///
    /// Panics if the opcode is not an `AluRs` variant.
    #[must_use]
    pub const fn alu_shift(&self) -> u32 {
        match self {
            Self::AluRs(v) => v.shift,
            _ => panic!("alu_shift: not an AluRs opcode"),
        }
    }

    /// Whether this is an `AluRs` (shifted register) opcode.
    #[must_use]
    pub const fn is_alu_rs(&self) -> bool {
        matches!(self, Self::AluRs(_))
    }

    /// Get the register size in bits.
    #[must_use]
    pub const fn get_bits_count(&self) -> u32 {
        self.register_size().bits()
    }

    /// Get the register size in bytes (bits / 8).
    #[must_use]
    pub const fn get_bytes_count(&self) -> u32 {
        self.get_bits_count() >> 3
    }

    /// Get the SIMD `Rd` field from any SIMD-class opcode.
    ///
    /// # Panics
    ///
    /// Panics if the opcode is not a SIMD variant.
    #[must_use]
    pub const fn simd_rd(&self) -> u32 {
        match self {
            Self::Simd(v) => v.rd,
            Self::SimdCvt(v) => v.simd.rd,
            Self::SimdShImm(v) => v.simd.rd,
            Self::SimdExt(v) => v.simd.rd,
            Self::SimdFcond(v) => v.simd.rd,
            Self::SimdFmov(v) => v.simd.rd,
            Self::SimdImm(v) => v.simd.rd,
            Self::SimdIns(v) => v.simd.rd,
            Self::SimdMemMs(v) => v.simd.rd,
            Self::SimdMemSs(v) => v.simd.rd,
            Self::SimdReg(v) => v.simd.rd,
            Self::SimdRegElem(v) => v.simd.rd,
            Self::SimdRegElemF(v) => v.simd.rd,
            Self::SimdTbl(v) => v.simd.rd,
            _ => panic!("simd_rd: not a SIMD opcode"),
        }
    }

    /// Get the SIMD `Rn` field from any SIMD-class opcode.
    ///
    /// # Panics
    ///
    /// Panics if the opcode is not a SIMD variant.
    #[must_use]
    pub const fn simd_rn(&self) -> u32 {
        match self {
            Self::Simd(v) => v.rn,
            Self::SimdCvt(v) => v.simd.rn,
            Self::SimdShImm(v) => v.simd.rn,
            Self::SimdExt(v) => v.simd.rn,
            Self::SimdFcond(v) => v.simd.rn,
            Self::SimdFmov(v) => v.simd.rn,
            Self::SimdImm(v) => v.simd.rn,
            Self::SimdIns(v) => v.simd.rn,
            Self::SimdMemMs(v) => v.simd.rn,
            Self::SimdMemSs(v) => v.simd.rn,
            Self::SimdReg(v) => v.simd.rn,
            Self::SimdRegElem(v) => v.simd.rn,
            Self::SimdRegElemF(v) => v.simd.rn,
            Self::SimdTbl(v) => v.simd.rn,
            _ => panic!("simd_rn: not a SIMD opcode"),
        }
    }

    /// Get the SIMD `Rm` field from SIMD register-class opcodes.
    ///
    /// # Panics
    ///
    /// Panics if the opcode does not have an `Rm` field.
    #[must_use]
    pub const fn simd_rm(&self) -> u32 {
        match self {
            Self::SimdExt(v) => v.rm,
            Self::SimdFcond(v) => v.rm,
            Self::SimdMemMs(v) => v.rm,
            Self::SimdMemSs(v) => v.rm,
            Self::SimdReg(v) => v.rm,
            Self::SimdRegElem(v) => v.rm,
            Self::SimdRegElemF(v) => v.rm,
            Self::SimdTbl(v) => v.rm,
            _ => panic!("simd_rm: opcode has no Rm field"),
        }
    }

    /// Get the SIMD `size` field (element size log2: 0=B, 1=H, 2=S, 3=D).
    ///
    /// # Panics
    ///
    /// Panics if the opcode is not a SIMD variant.
    #[must_use]
    pub const fn simd_size(&self) -> u32 {
        match self {
            Self::Simd(v) => v.size,
            Self::SimdCvt(v) => v.simd.size,
            Self::SimdShImm(v) => v.simd.size,
            Self::SimdExt(v) => v.simd.size,
            Self::SimdFcond(v) => v.simd.size,
            Self::SimdFmov(v) => v.simd.size,
            Self::SimdImm(v) => v.simd.size,
            Self::SimdIns(v) => v.simd.size,
            Self::SimdMemMs(v) => v.simd.size,
            Self::SimdMemSs(v) => v.simd.size,
            Self::SimdReg(v) => v.simd.size,
            Self::SimdRegElem(v) => v.simd.size,
            Self::SimdRegElemF(v) => v.simd.size,
            Self::SimdTbl(v) => v.simd.size,
            _ => panic!("simd_size: not a SIMD opcode"),
        }
    }

    /// Get the element index for a by-element SIMD opcode.
    ///
    /// # Panics
    ///
    /// Panics if the opcode is not a `SimdRegElem` or `SimdRegElemF`.
    #[must_use]
    pub const fn simd_index(&self) -> u32 {
        match self {
            Self::SimdRegElem(v) => v.index,
            Self::SimdRegElemF(v) => v.index,
            _ => panic!("simd_index: not a by-element SIMD opcode"),
        }
    }

    /// Get the number of element pairs: `GetBytesCount() >> (Size + 1)`.
    #[must_use]
    pub const fn get_pairs_count(&self) -> u32 {
        self.get_bytes_count() >> (self.simd_size() + 1)
    }

    /// Create an undefined instruction.
    #[must_use]
    pub const fn undefined(address: u64, op_code: u32) -> Self {
        Self::Undefined(OpCodeBase {
            address,
            raw_op_code: op_code,
            inst_name: InstName::Und,
            register_size: RegisterSize::Int64,
        })
    }
}

// ===========================================================================
// ALU types
// ===========================================================================

/// ALU base: Rd, Rn, `DataOp`.
#[derive(Debug, Clone, Copy)]
pub struct OpCodeAlu {
    /// Common fields.
    pub base: OpCodeBase,
    /// Destination register.
    pub rd: u32,
    /// First source register.
    pub rn: u32,
    /// Data operation type.
    pub data_op: DataOp,
}

impl OpCodeAlu {
    /// Decode from a raw instruction word.
    #[must_use]
    pub fn create(inst_name: InstName, address: u64, op_code: u32) -> OpCode {
        OpCode::Alu(Self::decode(inst_name, address, op_code))
    }

    pub(crate) fn decode(inst_name: InstName, address: u64, op_code: u32) -> Self {
        let mut b = base(inst_name, address, op_code);
        b.register_size = if (op_code >> 31) != 0 {
            RegisterSize::Int64
        } else {
            RegisterSize::Int32
        };
        Self {
            base: b,
            rd: op_code & 0x1F,
            rn: (op_code >> 5) & 0x1F,
            data_op: DataOp::from_raw(((op_code >> 24) & 0x3) as u8).unwrap_or(DataOp::Adr),
        }
    }
}

/// ALU with immediate operand.
#[derive(Debug, Clone, Copy)]
pub struct OpCodeAluImm {
    /// ALU base fields.
    pub alu: OpCodeAlu,
    /// Decoded immediate value.
    pub immediate: i64,
}

impl OpCodeAluImm {
    /// Decode from a raw instruction word.
    #[must_use]
    pub fn create(inst_name: InstName, address: u64, op_code: u32) -> OpCode {
        let alu = OpCodeAlu::decode(inst_name, address, op_code);

        let (immediate, undefined) = match alu.data_op {
            DataOp::Arithmetic => {
                let mut imm = i64::from((op_code >> 10) & 0xFFF);
                let shift = (op_code >> 22) & 3;
                imm <<= shift * 12;
                (imm, false)
            }
            DataOp::Logical => decoder_helper::decode_bit_mask(op_code, true)
                .map_or((0, true), |bm| (bm.wmask, false)),
            _ => (0, true),
        };

        let mut result = Self { alu, immediate };
        if undefined {
            result.alu.base.inst_name = InstName::Und;
        }
        OpCode::AluImm(result)
    }
}

/// ALU with shifted register.
#[derive(Debug, Clone, Copy)]
pub struct OpCodeAluRs {
    /// ALU base fields.
    pub alu: OpCodeAlu,
    /// Shift amount.
    pub shift: u32,
    /// Second source register.
    pub rm: u32,
    /// Shift type.
    pub shift_type: ShiftType,
}

impl OpCodeAluRs {
    /// Decode from a raw instruction word.
    #[must_use]
    pub fn create(inst_name: InstName, address: u64, op_code: u32) -> OpCode {
        let alu = OpCodeAlu::decode(inst_name, address, op_code);
        let shift_amount = (op_code >> 10) & 0x3F;

        if shift_amount >= alu.base.register_size.bits() {
            let mut b = alu.base;
            b.inst_name = InstName::Und;
            return OpCode::Undefined(b);
        }

        OpCode::AluRs(Self {
            alu,
            shift: shift_amount,
            rm: (op_code >> 16) & 0x1F,
            shift_type: ShiftType::from_raw(((op_code >> 22) & 0x3) as u8)
                .unwrap_or(ShiftType::Lsl),
        })
    }
}

/// ALU with extended register.
#[derive(Debug, Clone, Copy)]
pub struct OpCodeAluRx {
    /// ALU base fields.
    pub alu: OpCodeAlu,
    /// Shift amount (0-4).
    pub shift: u32,
    /// Second source register.
    pub rm: u32,
    /// Extend type.
    pub int_type: IntType,
}

impl OpCodeAluRx {
    /// Decode from a raw instruction word.
    #[must_use]
    pub fn create(inst_name: InstName, address: u64, op_code: u32) -> OpCode {
        let alu = OpCodeAlu::decode(inst_name, address, op_code);
        OpCode::AluRx(Self {
            alu,
            shift: (op_code >> 10) & 0x7,
            rm: (op_code >> 16) & 0x1F,
            int_type: IntType::from_raw(((op_code >> 13) & 0x7) as u8).unwrap_or(IntType::UInt8),
        })
    }
}

/// ALU binary (Rd, Rn, Rm) -- e.g. CRC32.
#[derive(Debug, Clone, Copy)]
pub struct OpCodeAluBinary {
    /// ALU base fields.
    pub alu: OpCodeAlu,
    /// Second source register.
    pub rm: u32,
}

impl OpCodeAluBinary {
    /// Decode from a raw instruction word.
    #[must_use]
    pub fn create(inst_name: InstName, address: u64, op_code: u32) -> OpCode {
        let alu = OpCodeAlu::decode(inst_name, address, op_code);
        OpCode::AluBinary(Self {
            alu,
            rm: (op_code >> 16) & 0x1F,
        })
    }
}

// ===========================================================================
// Address types
// ===========================================================================

/// ADR / ADRP: PC-relative address.
#[derive(Debug, Clone, Copy)]
pub struct OpCodeAdr {
    /// Common fields.
    pub base: OpCodeBase,
    /// Destination register.
    pub rd: u32,
    /// Computed immediate (PC + offset).
    pub immediate: i64,
}

impl OpCodeAdr {
    /// Decode from a raw instruction word.
    #[must_use]
    pub fn create(inst_name: InstName, address: u64, op_code: u32) -> OpCode {
        let b = base(inst_name, address, op_code);
        let rd = op_code & 0x1F;

        // The 21-bit PC-relative immediate is split into `immhi` (bits [23:5], the
        // high 19 bits) and `immlo` (bits [30:29], the low 2 bits); combine them
        // and sign-extend the 21-bit value. Extracting `immhi` as exactly bits
        // [23:5] matters: a one-shot `(op_code << 40) >> 43` would instead capture
        // bits [23:3], polluting the low two bits with `Rd[4:3]` and corrupting the
        // immediate whenever those bits differ from `immlo`.
        let imm_hi = i64::from((op_code >> 5) & 0x7_FFFF);
        let imm_lo = i64::from((op_code >> 29) & 3);
        let immediate = ((imm_hi << 2) | imm_lo) << 43 >> 43;

        OpCode::Adr(Self {
            base: b,
            rd,
            immediate,
        })
    }
}

// ===========================================================================
// Bitfield types
// ===========================================================================

/// BFM / SBFM / UBFM bitfield manipulation.
#[derive(Debug, Clone, Copy)]
pub struct OpCodeBfm {
    /// Common fields.
    pub base: OpCodeBase,
    /// Destination register.
    pub rd: u32,
    /// Source register.
    pub rn: u32,
    /// Rotated bitmask.
    pub wmask: i64,
    /// Transfer mask.
    pub tmask: i64,
    /// immS value.
    pub pos: u32,
    /// immR value.
    pub shift: u32,
}

impl OpCodeBfm {
    /// Decode from a raw instruction word.
    #[must_use]
    pub const fn create(inst_name: InstName, address: u64, op_code: u32) -> OpCode {
        let mut b = base_sized(inst_name, address, op_code);

        if let Some(bm) = decoder_helper::decode_bit_mask(op_code, false) {
            OpCode::Bfm(Self {
                base: b,
                rd: op_code & 0x1F,
                rn: (op_code >> 5) & 0x1F,
                wmask: bm.wmask,
                tmask: bm.tmask,
                pos: bm.pos,
                shift: bm.shift,
            })
        } else {
            b.inst_name = InstName::Und;
            OpCode::Undefined(b)
        }
    }
}

// ===========================================================================
// Branch types
// ===========================================================================

/// Branch with immediate (base).
#[derive(Debug, Clone, Copy)]
pub struct OpCodeBImm {
    /// Common fields.
    pub base: OpCodeBase,
    /// Branch target address.
    pub immediate: i64,
}

impl OpCodeBImm {
    /// Decode from a raw instruction word.
    #[must_use]
    pub const fn create(inst_name: InstName, address: u64, op_code: u32) -> OpCode {
        OpCode::BImm(Self {
            base: base(inst_name, address, op_code),
            immediate: 0,
        })
    }
}

/// Unconditional branch (B, BL).
#[derive(Debug, Clone, Copy)]
pub struct OpCodeBImmAl {
    /// Branch base fields.
    pub bimm: OpCodeBImm,
}

impl OpCodeBImmAl {
    /// Decode from a raw instruction word.
    #[must_use]
    pub const fn create(inst_name: InstName, address: u64, op_code: u32) -> OpCode {
        let immediate = address as i64 + decoder_helper::decode_imm26_2(op_code as i32);
        OpCode::BImmAl(Self {
            bimm: OpCodeBImm {
                base: base(inst_name, address, op_code),
                immediate,
            },
        })
    }
}

/// Conditional branch (B.cond).
#[derive(Debug, Clone, Copy)]
pub struct OpCodeBImmCond {
    /// Branch base fields.
    pub bimm: OpCodeBImm,
    /// Condition code.
    pub cond: Condition,
}

impl OpCodeBImmCond {
    /// Decode from a raw instruction word.
    #[must_use]
    pub fn create(inst_name: InstName, address: u64, op_code: u32) -> OpCode {
        let o0 = (op_code >> 4) & 1;
        if o0 != 0 {
            let mut b = base(inst_name, address, op_code);
            b.inst_name = InstName::Und;
            return OpCode::Undefined(b);
        }

        let cond = Condition::from_raw((op_code & 0xF) as u8).unwrap_or(Condition::Al);
        let immediate = address as i64 + decoder_helper::decode_imm_s19_2(op_code as i32);

        OpCode::BImmCond(Self {
            bimm: OpCodeBImm {
                base: base(inst_name, address, op_code),
                immediate,
            },
            cond,
        })
    }
}

/// Compare-and-branch (CBZ, CBNZ).
#[derive(Debug, Clone, Copy)]
pub struct OpCodeBImmCmp {
    /// Branch base fields.
    pub bimm: OpCodeBImm,
    /// Register to test.
    pub rt: u32,
}

impl OpCodeBImmCmp {
    /// Decode from a raw instruction word.
    #[must_use]
    pub const fn create(inst_name: InstName, address: u64, op_code: u32) -> OpCode {
        let b = base_sized(inst_name, address, op_code);
        let immediate = address as i64 + decoder_helper::decode_imm_s19_2(op_code as i32);

        OpCode::BImmCmp(Self {
            bimm: OpCodeBImm { base: b, immediate },
            rt: op_code & 0x1F,
        })
    }
}

/// Test-and-branch (TBZ, TBNZ).
#[derive(Debug, Clone, Copy)]
pub struct OpCodeBImmTest {
    /// Branch base fields.
    pub bimm: OpCodeBImm,
    /// Register to test.
    pub rt: u32,
    /// Bit position to test.
    pub bit: u32,
}

impl OpCodeBImmTest {
    /// Decode from a raw instruction word.
    #[must_use]
    pub const fn create(inst_name: InstName, address: u64, op_code: u32) -> OpCode {
        let immediate = address as i64 + decoder_helper::decode_imm_s14_2(op_code as i32);

        OpCode::BImmTest(Self {
            bimm: OpCodeBImm {
                base: base(inst_name, address, op_code),
                immediate,
            },
            rt: op_code & 0x1F,
            bit: ((op_code >> 19) & 0x1F) | ((op_code >> 26) & 0x20),
        })
    }
}

/// Register branch (BR, BLR, RET).
#[derive(Debug, Clone, Copy)]
pub struct OpCodeBReg {
    /// Common fields.
    pub base: OpCodeBase,
    /// Branch target register.
    pub rn: u32,
}

impl OpCodeBReg {
    /// Decode from a raw instruction word.
    #[must_use]
    pub const fn create(inst_name: InstName, address: u64, op_code: u32) -> OpCode {
        let rn = (op_code >> 5) & 0x1F;

        // Validate reserved fields.
        let is_valid = op_code.trailing_zeros() >= 5  // Rd must be 0
            && (op_code >> 10).trailing_zeros() >= 5; // op2 must be 0

        if !is_valid {
            let mut b = base(inst_name, address, op_code);
            b.inst_name = InstName::Und;
            return OpCode::Undefined(b);
        }

        OpCode::BReg(Self {
            base: base(inst_name, address, op_code),
            rn,
        })
    }

    /// Decode `RETAA`/`RETAB` (ARMv8.3 Pointer Authentication return via `X30`).
    ///
    /// Unlike plain `RET`, the encoding fixes bits `[9:5]` to `11111` while
    /// implicitly returning to `LR` (`X30`).
    #[must_use]
    pub const fn create_ret_auth(inst_name: InstName, address: u64, op_code: u32) -> OpCode {
        OpCode::BReg(Self {
            base: base(inst_name, address, op_code),
            rn: 30,
        })
    }

    /// Decode `BRAA`/`BRAB`/`BRAAZ`/`BRABZ`/`BLRAA`/`BLRAB`/`BLRAAZ`/`BLRABZ`
    /// (ARMv8.3 Pointer Authentication indirect branch/call via `Rn`).
    #[must_use]
    pub const fn create_auth(inst_name: InstName, address: u64, op_code: u32) -> OpCode {
        OpCode::BReg(Self {
            base: base(inst_name, address, op_code),
            rn: (op_code >> 5) & 0x1F,
        })
    }
}

// ===========================================================================
// Conditional types
// ===========================================================================

/// Conditional compare (CCMN, CCMP).
#[derive(Debug, Clone, Copy)]
pub struct OpCodeCcmp {
    /// ALU base fields.
    pub alu: OpCodeAlu,
    /// NZCV flags to set on condition-false.
    pub nzcv: u32,
    /// Condition.
    pub cond: Condition,
    /// Register or immediate (Rm or imm5).
    pub rm_imm: u32,
}

impl OpCodeCcmp {
    /// Decode from a raw instruction word.
    #[must_use]
    pub fn create(inst_name: InstName, address: u64, op_code: u32) -> OpCode {
        let mut alu = OpCodeAlu::decode(inst_name, address, op_code);

        let o3 = (op_code >> 4) & 1;
        if o3 != 0 {
            alu.base.inst_name = InstName::Und;
            return OpCode::Undefined(alu.base);
        }

        alu.rd = ZR;

        OpCode::Ccmp(Self {
            alu,
            nzcv: op_code & 0xF,
            cond: Condition::from_raw(((op_code >> 12) & 0xF) as u8).unwrap_or(Condition::Al),
            rm_imm: (op_code >> 16) & 0x1F,
        })
    }

    pub(crate) fn decode(inst_name: InstName, address: u64, op_code: u32) -> Option<Self> {
        let mut alu = OpCodeAlu::decode(inst_name, address, op_code);
        let o3 = (op_code >> 4) & 1;
        if o3 != 0 {
            return None;
        }
        alu.rd = ZR;
        Some(Self {
            alu,
            nzcv: op_code & 0xF,
            cond: Condition::from_raw(((op_code >> 12) & 0xF) as u8).unwrap_or(Condition::Al),
            rm_imm: (op_code >> 16) & 0x1F,
        })
    }
}

/// Conditional compare with immediate.
#[derive(Debug, Clone, Copy)]
pub struct OpCodeCcmpImm {
    /// Ccmp base fields.
    pub ccmp: OpCodeCcmp,
}

impl OpCodeCcmpImm {
    /// The immediate value (aliased from `rm_imm`).
    #[must_use]
    pub const fn immediate(&self) -> i64 {
        self.ccmp.rm_imm as i64
    }

    /// Decode from a raw instruction word.
    #[must_use]
    pub fn create(inst_name: InstName, address: u64, op_code: u32) -> OpCode {
        OpCodeCcmp::decode(inst_name, address, op_code).map_or_else(
            || OpCode::undefined(address, op_code),
            |ccmp| OpCode::CcmpImm(Self { ccmp }),
        )
    }
}

/// Conditional compare with register.
#[derive(Debug, Clone, Copy)]
pub struct OpCodeCcmpReg {
    /// Ccmp base fields.
    pub ccmp: OpCodeCcmp,
}

impl OpCodeCcmpReg {
    /// The register index (aliased from `rm_imm`).
    #[must_use]
    pub const fn rm(&self) -> u32 {
        self.ccmp.rm_imm
    }

    /// Shift amount (always 0 for CCMP register form).
    #[must_use]
    #[allow(clippy::unused_self)]
    pub const fn shift(&self) -> u32 {
        0
    }

    /// Shift type (always LSL for CCMP register form).
    #[must_use]
    #[allow(clippy::unused_self)]
    pub const fn shift_type(&self) -> ShiftType {
        ShiftType::Lsl
    }

    /// Decode from a raw instruction word.
    #[must_use]
    pub fn create(inst_name: InstName, address: u64, op_code: u32) -> OpCode {
        OpCodeCcmp::decode(inst_name, address, op_code).map_or_else(
            || OpCode::undefined(address, op_code),
            |ccmp| OpCode::CcmpReg(Self { ccmp }),
        )
    }
}

/// Conditional select (CSEL, CSINC, CSINV, CSNEG).
#[derive(Debug, Clone, Copy)]
pub struct OpCodeCsel {
    /// Common fields.
    pub base: OpCodeBase,
    /// Destination register.
    pub rd: u32,
    /// First source register.
    pub rn: u32,
    /// Second source register.
    pub rm: u32,
    /// Condition.
    pub cond: Condition,
}

impl OpCodeCsel {
    /// Decode from a raw instruction word.
    #[must_use]
    pub fn create(inst_name: InstName, address: u64, op_code: u32) -> OpCode {
        OpCode::Csel(Self {
            base: base_sized(inst_name, address, op_code),
            rd: op_code & 0x1F,
            rn: (op_code >> 5) & 0x1F,
            rm: (op_code >> 16) & 0x1F,
            cond: Condition::from_raw(((op_code >> 12) & 0xF) as u8).unwrap_or(Condition::Al),
        })
    }
}

// ===========================================================================
// Exception
// ===========================================================================

/// Exception generating instruction (SVC, BRK, HVC, SMC).
#[derive(Debug, Clone, Copy)]
pub struct OpCodeException {
    /// Common fields.
    pub base: OpCodeBase,
    /// Exception ID (16-bit immediate).
    pub id: u32,
}

impl OpCodeException {
    /// Decode from a raw instruction word.
    #[must_use]
    pub const fn create(inst_name: InstName, address: u64, op_code: u32) -> OpCode {
        OpCode::Exception(Self {
            base: base(inst_name, address, op_code),
            id: (op_code >> 5) & 0xFFFF,
        })
    }
}

// ===========================================================================
// Move
// ===========================================================================

/// Move wide (MOVZ, MOVN, MOVK).
#[derive(Debug, Clone, Copy)]
pub struct OpCodeMov {
    /// Common fields.
    pub base: OpCodeBase,
    /// Destination register.
    pub rd: u32,
    /// 16-bit immediate value (shifted).
    pub immediate: i64,
    /// Bit position of the immediate (0, 16, 32, 48).
    pub bit: u32,
}

impl OpCodeMov {
    /// Decode from a raw instruction word.
    #[must_use]
    pub fn create(inst_name: InstName, address: u64, op_code: u32) -> OpCode {
        let hw = (op_code >> 21) & 3;
        let bit = hw * 16;
        let immediate = i64::from((op_code >> 5) & 0xFFFF) << bit;

        OpCode::Mov(Self {
            base: base_sized(inst_name, address, op_code),
            rd: op_code & 0x1F,
            immediate,
            bit,
        })
    }
}

// ===========================================================================
// Multiply
// ===========================================================================

/// Multiply accumulate (MADD, MSUB, SMADDL, SMSUBL, UMADDL, UMSUBL).
#[derive(Debug, Clone, Copy)]
pub struct OpCodeMul {
    /// ALU base fields.
    pub alu: OpCodeAlu,
    /// Accumulate register.
    pub ra: u32,
    /// Multiplier register.
    pub rm: u32,
}

impl OpCodeMul {
    /// Decode from a raw instruction word.
    #[must_use]
    pub fn create(inst_name: InstName, address: u64, op_code: u32) -> OpCode {
        let alu = OpCodeAlu::decode(inst_name, address, op_code);
        OpCode::Mul(Self {
            alu,
            ra: (op_code >> 10) & 0x1F,
            rm: (op_code >> 16) & 0x1F,
        })
    }
}

// ===========================================================================
// System
// ===========================================================================

/// System instruction (MRS, MSR, SYS, DMB, DSB, ISB, CLREX, HINT, etc.).
#[derive(Debug, Clone, Copy)]
pub struct OpCodeSystem {
    /// Common fields.
    pub base: OpCodeBase,
    /// Rt register (transfer register).
    pub rt: u32,
    /// Op2 field.
    pub op2: u32,
    /// `CRm` field.
    pub crm: u32,
    /// `CRn` field.
    pub crn: u32,
    /// Op1 field.
    pub op1: u32,
    /// Op0 field.
    pub op0: u32,
}

impl OpCodeSystem {
    /// Decode from a raw instruction word.
    #[must_use]
    pub const fn create(inst_name: InstName, address: u64, op_code: u32) -> OpCode {
        OpCode::System(Self {
            base: base(inst_name, address, op_code),
            rt: op_code & 0x1F,
            op2: (op_code >> 5) & 0x7,
            crm: (op_code >> 8) & 0xF,
            crn: (op_code >> 12) & 0xF,
            op1: (op_code >> 16) & 0x7,
            // Mirrors C# `OpCodeSystem`: bit 20 is forced to 1 so SYS/SYSL
            // (`op0=01`, e.g. `DC ZVA`, `IC IVAU`) share the `0b11` packed-ID
            // namespace used by `InstEmitSystem`.
            op0: ((op_code >> 19) & 0x1) | 2,
        })
    }
}

// ===========================================================================
// Memory types
// ===========================================================================

/// Memory access base (Rt, Rn, Size).
#[derive(Debug, Clone, Copy)]
pub struct OpCodeMem {
    /// Common fields.
    pub base: OpCodeBase,
    /// Transfer register.
    pub rt: u32,
    /// Base register.
    pub rn: u32,
    /// Access size (log2 bytes: 0=byte, 1=half, 2=word, 3=dword).
    pub size: u32,
    /// Whether to sign-extend to 64-bit.
    pub extend64: bool,
}

impl OpCodeMem {
    /// Decode from a raw instruction word.
    #[must_use]
    pub const fn create(inst_name: InstName, address: u64, op_code: u32) -> OpCode {
        OpCode::Mem(Self::decode(inst_name, address, op_code))
    }

    pub(crate) const fn decode(inst_name: InstName, address: u64, op_code: u32) -> Self {
        Self {
            base: base(inst_name, address, op_code),
            rt: op_code & 0x1F,
            rn: (op_code >> 5) & 0x1F,
            size: (op_code >> 30) & 0x3,
            extend64: false,
        }
    }
}

/// Memory operation addressing mode.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
enum MemOp {
    Unscaled = 0,
    PostIndexed = 1,
    Unprivileged = 2,
    PreIndexed = 3,
    Unsigned = 4,
}

/// Memory with immediate offset.
#[derive(Debug, Clone, Copy)]
pub struct OpCodeMemImm {
    /// Memory base fields.
    pub mem: OpCodeMem,
    /// Signed immediate offset.
    pub immediate: i64,
    /// Whether writeback is enabled.
    pub wback: bool,
    /// Whether this is post-indexed.
    pub post_idx: bool,
    /// Whether this uses unscaled offset.
    pub unscaled: bool,
}

impl OpCodeMemImm {
    /// Decode from a raw instruction word.
    #[must_use]
    pub fn create(inst_name: InstName, address: u64, op_code: u32) -> OpCode {
        let mut mem = OpCodeMem::decode(inst_name, address, op_code);
        mem.extend64 = ((op_code >> 22) & 3) == 2;

        let wback_bit = ((op_code >> 24) & 1) == 0;
        let mem_type = if wback_bit {
            match (op_code >> 10) & 3 {
                0 => MemOp::Unscaled,
                1 => MemOp::PostIndexed,
                2 => MemOp::Unprivileged,
                3 => MemOp::PreIndexed,
                _ => unreachable!(),
            }
        } else {
            MemOp::Unsigned
        };

        let post_idx = mem_type == MemOp::PostIndexed;
        let unscaled = matches!(mem_type, MemOp::Unscaled | MemOp::Unprivileged);
        let wback = if unscaled { false } else { wback_bit };

        let immediate = if wback || unscaled {
            // 9-bit signed immediate
            ((op_code as i32) << 11) >> 23
        } else {
            // 12-bit unsigned immediate, scaled
            (((op_code >> 10) & 0xFFF) << mem.size) as i32
        };

        OpCode::MemImm(Self {
            mem,
            immediate: i64::from(immediate),
            wback,
            post_idx,
            unscaled,
        })
    }

    /// Decode `LDRAA`/`LDRAB` (ARMv8.3 Pointer Authentication 64-bit load with
    /// 10-bit signed scaled offset `S:imm9 << 3` and optional pre-index writeback `W`).
    #[must_use]
    pub const fn create_ldra(inst_name: InstName, address: u64, op_code: u32) -> OpCode {
        let mut mem = OpCodeMem::decode(inst_name, address, op_code);
        mem.size = 3;
        mem.extend64 = false;
        let s = (op_code >> 22) & 1;
        let imm9 = (op_code >> 12) & 0x1FF;
        let raw10 = ((s << 9) | imm9) as i32;
        // Sign-extend 10-bit immediate and scale by 8 bytes.
        let simm = ((raw10 << 22) >> 22) * 8;
        let wback = ((op_code >> 11) & 1) != 0;
        OpCode::MemImm(Self {
            mem,
            immediate: simm as i64,
            wback,
            post_idx: false,
            unscaled: false,
        })
    }
}

/// Memory with register offset.
#[derive(Debug, Clone, Copy)]
pub struct OpCodeMemReg {
    /// Memory base fields.
    pub mem: OpCodeMem,
    /// Shift amount.
    pub shift: u32,
    /// Offset register.
    pub rm: u32,
    /// Extend type.
    pub int_type: IntType,
}

impl OpCodeMemReg {
    /// Decode from a raw instruction word.
    #[must_use]
    pub fn create(inst_name: InstName, address: u64, op_code: u32) -> OpCode {
        let mut mem = OpCodeMem::decode(inst_name, address, op_code);
        mem.extend64 = ((op_code >> 22) & 3) == 2;

        let s_bit = ((op_code >> 12) & 1) != 0;
        let shift = if s_bit { mem.size } else { 0 };

        OpCode::MemReg(Self {
            mem,
            shift,
            rm: (op_code >> 16) & 0x1F,
            int_type: IntType::from_raw(((op_code >> 13) & 0x7) as u8).unwrap_or(IntType::UInt8),
        })
    }
}

/// Exclusive memory access (LDXR, STXR, LDAXR, STLXR, etc.).
#[derive(Debug, Clone, Copy)]
pub struct OpCodeMemEx {
    /// Memory base fields.
    pub mem: OpCodeMem,
    /// Second transfer register (for pair operations).
    pub rt2: u32,
    /// Status register (for store-exclusive).
    pub rs: u32,
}

impl OpCodeMemEx {
    /// Decode from a raw instruction word.
    #[must_use]
    pub const fn create(inst_name: InstName, address: u64, op_code: u32) -> OpCode {
        let mem = OpCodeMem::decode(inst_name, address, op_code);
        OpCode::MemEx(Self {
            mem,
            rt2: (op_code >> 10) & 0x1F,
            rs: (op_code >> 16) & 0x1F,
        })
    }

    /// Decode `CASP`/`CASPA`/`CASPL`/`CASPAL` (ARMv8.1 LSE compare-and-swap pair).
    ///
    /// Bit 30 (`sz`) selects 32-bit pair (`size = 2`) vs 64-bit pair (`size = 3`).
    /// Odd `Rs` or `Rt` registers are unallocated (`Undefined`).
    #[must_use]
    pub const fn create_casp(inst_name: InstName, address: u64, op_code: u32) -> OpCode {
        let mut mem = OpCodeMem::decode(inst_name, address, op_code);
        let rs = (op_code >> 16) & 0x1F;
        let rt = mem.rt;
        if ((rs | rt) & 1) != 0 {
            let mut b = base(inst_name, address, op_code);
            b.inst_name = InstName::Und;
            return OpCode::Undefined(b);
        }
        mem.size = 2 + ((op_code >> 30) & 1);
        OpCode::MemEx(Self {
            mem,
            rt2: (op_code >> 10) & 0x1F,
            rs,
        })
    }
}

/// Literal load (PC-relative).
#[derive(Debug, Clone, Copy)]
pub struct OpCodeMemLit {
    /// Common fields.
    pub base: OpCodeBase,
    /// Transfer register.
    pub rt: u32,
    /// PC-relative target address.
    pub immediate: i64,
    /// Access size (log2).
    pub size: u32,
    /// Whether the loaded value is sign-extended.
    pub signed: bool,
    /// Whether this is a prefetch operation.
    pub prefetch: bool,
}

impl OpCodeMemLit {
    /// Decode from a raw instruction word.
    #[must_use]
    pub fn create(inst_name: InstName, address: u64, op_code: u32) -> OpCode {
        let opc = (op_code >> 30) & 3;
        let (size, signed, prefetch) = match opc {
            0 => (2, false, false), // LDR W
            1 => (3, false, false), // LDR X
            2 => (2, true, false),  // LDRSW
            3 => (0, false, true),  // PRFM
            _ => unreachable!(),
        };

        let immediate = address as i64 + decoder_helper::decode_imm_s19_2(op_code as i32);

        OpCode::MemLit(Self {
            base: base(inst_name, address, op_code),
            rt: op_code & 0x1F,
            immediate,
            size,
            signed,
            prefetch,
        })
    }
}

/// Load/store pair (LDP, STP, LDNP, STNP, LDPSW).
#[derive(Debug, Clone, Copy)]
pub struct OpCodeMemPair {
    /// Memory base fields.
    pub mem: OpCodeMem,
    /// Second transfer register.
    pub rt2: u32,
    /// Signed offset (scaled by access size).
    pub immediate: i64,
    /// Whether writeback is enabled.
    pub wback: bool,
    /// Whether this is post-indexed.
    pub post_idx: bool,
}

impl OpCodeMemPair {
    /// Decode from a raw instruction word.
    #[must_use]
    pub fn create(inst_name: InstName, address: u64, op_code: u32) -> OpCode {
        let mut mem = OpCodeMem::decode(inst_name, address, op_code);
        let opc = (op_code >> 30) & 3;

        mem.extend64 = opc == 1; // LDPSW
        // Access size is the *word* width: bit31 selects 4-byte (opc 00/01) vs
        // 8-byte (opc 10). LDPSW (opc=01) reads 4-byte words, then sign-extends.
        mem.size = ((op_code >> 31) & 1) | 2;

        let idx_mode = (op_code >> 23) & 3;
        let wback = idx_mode != 0 && ((op_code >> 23) & 1) != 0;
        let post_idx = idx_mode == 1;

        let imm7 = ((op_code as i32) << 10) >> 25;
        let immediate = i64::from(imm7) << mem.size;

        OpCode::MemPair(Self {
            mem,
            rt2: (op_code >> 10) & 0x1F,
            immediate,
            wback,
            post_idx,
        })
    }
}

// ===========================================================================
// SIMD types
// ===========================================================================

/// SIMD base: Size field and common registers.
#[derive(Debug, Clone, Copy)]
pub struct OpCodeSimd {
    /// Common fields.
    pub base: OpCodeBase,
    /// Destination register.
    pub rd: u32,
    /// First source register.
    pub rn: u32,
    /// Element size (log2 bytes).
    pub size: u32,
}

impl OpCodeSimd {
    /// Decode from a raw instruction word.
    #[must_use]
    pub const fn create(inst_name: InstName, address: u64, op_code: u32) -> OpCode {
        let q = ((op_code >> 30) & 1) != 0;
        let mut b = base(inst_name, address, op_code);
        b.register_size = if q {
            RegisterSize::Simd128
        } else {
            RegisterSize::Simd64
        };

        OpCode::Simd(Self {
            base: b,
            rd: op_code & 0x1F,
            rn: (op_code >> 5) & 0x1F,
            size: (op_code >> 22) & 0x3,
        })
    }

    pub(crate) const fn decode(inst_name: InstName, address: u64, op_code: u32) -> Self {
        let q = ((op_code >> 30) & 1) != 0;
        let mut b = base(inst_name, address, op_code);
        b.register_size = if q {
            RegisterSize::Simd128
        } else {
            RegisterSize::Simd64
        };

        Self {
            base: b,
            rd: op_code & 0x1F,
            rn: (op_code >> 5) & 0x1F,
            size: (op_code >> 22) & 0x3,
        }
    }
}

/// SIMD register-register operation.
#[derive(Debug, Clone, Copy)]
pub struct OpCodeSimdReg {
    /// SIMD base fields.
    pub simd: OpCodeSimd,
    /// Second source register.
    pub rm: u32,
    /// Operation bit (from bit 29 usually).
    pub bit: bool,
}

impl OpCodeSimdReg {
    /// Decode from a raw instruction word.
    #[must_use]
    pub const fn create(inst_name: InstName, address: u64, op_code: u32) -> OpCode {
        let simd = OpCodeSimd::decode(inst_name, address, op_code);
        OpCode::SimdReg(Self {
            simd,
            rm: (op_code >> 16) & 0x1F,
            bit: ((op_code >> 29) & 1) != 0,
        })
    }
}

/// SIMD conversion.
#[derive(Debug, Clone, Copy)]
pub struct OpCodeSimdCvt {
    /// SIMD base fields.
    pub simd: OpCodeSimd,
    /// Fixed-point fractional bits.
    pub fbits: u32,
}

impl OpCodeSimdCvt {
    /// Decode from a raw instruction word.
    #[must_use]
    pub const fn create(inst_name: InstName, address: u64, op_code: u32) -> OpCode {
        let mut simd = OpCodeSimd::decode(inst_name, address, op_code);
        let sf = (op_code >> 31) & 1;
        let scale = (op_code >> 10) & 0x3F;
        let fbits = 64 - scale;

        // The GP register involved in a scalar GP<->FP conversion is sized by `sf`
        // (bit 31), not the SIMD `Q` bit `OpCodeSimd` keyed on. Mirrors C#
        // `OpCodeSimdCvt`, and is what the `*_gp` emitters read to pick the 32- vs
        // 64-bit integer width (and the source sign-extension for `SCVTF`).
        simd.base.register_size = if sf != 0 {
            RegisterSize::Int64
        } else {
            RegisterSize::Int32
        };

        OpCode::SimdCvt(Self { simd, fbits })
    }
}

/// SIMD extract (EXT).
#[derive(Debug, Clone, Copy)]
pub struct OpCodeSimdExt {
    /// SIMD base fields.
    pub simd: OpCodeSimd,
    /// Second source register.
    pub rm: u32,
    /// Byte index for extraction.
    pub imm4: u32,
}

impl OpCodeSimdExt {
    /// Decode from a raw instruction word.
    #[must_use]
    pub const fn create(inst_name: InstName, address: u64, op_code: u32) -> OpCode {
        let simd = OpCodeSimd::decode(inst_name, address, op_code);
        OpCode::SimdExt(Self {
            simd,
            rm: (op_code >> 16) & 0x1F,
            imm4: (op_code >> 11) & 0xF,
        })
    }
}

/// SIMD floating-point conditional compare (FCCMP, FCCMPE).
#[derive(Debug, Clone, Copy)]
pub struct OpCodeSimdFcond {
    /// SIMD base fields.
    pub simd: OpCodeSimd,
    /// Second source register.
    pub rm: u32,
    /// NZCV flags.
    pub nzcv: u32,
    /// Condition.
    pub cond: Condition,
}

impl OpCodeSimdFcond {
    /// Decode from a raw instruction word.
    #[must_use]
    pub fn create(inst_name: InstName, address: u64, op_code: u32) -> OpCode {
        let simd = OpCodeSimd::decode(inst_name, address, op_code);
        OpCode::SimdFcond(Self {
            simd,
            rm: (op_code >> 16) & 0x1F,
            nzcv: op_code & 0xF,
            cond: Condition::from_raw(((op_code >> 12) & 0xF) as u8).unwrap_or(Condition::Al),
        })
    }
}

/// SIMD floating-point move (FMOV scalar immediate, and to/from GP/SIMD).
#[derive(Debug, Clone, Copy)]
pub struct OpCodeSimdFmov {
    /// SIMD base fields.
    pub simd: OpCodeSimd,
    /// Decoded floating-point immediate (only meaningful for `Fmov_Si`).
    ///
    /// The register-form FMOVs that share this decoder read it from fixed
    /// opcode bits and never use the value.
    pub immediate: i64,
}

impl OpCodeSimdFmov {
    /// Decode from a raw instruction word.
    ///
    /// Expands the 8-bit `imm8` field (bits `[20:13]`) into the full FP32/FP64
    /// bit pattern selected by the size field (bits `[23:22]`), mirroring C#
    /// `OpCodeSimdFmov`.
    #[must_use]
    pub fn create(inst_name: InstName, address: u64, op_code: u32) -> OpCode {
        let simd = OpCodeSimd::decode(inst_name, address, op_code);

        let imm8 = (op_code >> 13) & 0xff;
        let immediate = if simd.size == 0 {
            i64::from(decoder_helper::expand_imm8_to_fp32(imm8))
        } else {
            decoder_helper::expand_imm8_to_fp64(u64::from(imm8)) as i64
        };

        OpCode::SimdFmov(Self { simd, immediate })
    }
}

/// SIMD immediate.
#[derive(Debug, Clone, Copy)]
pub struct OpCodeSimdImm {
    /// SIMD base fields.
    pub simd: OpCodeSimd,
    /// Decoded immediate value.
    pub immediate: i64,
}

impl OpCodeSimdImm {
    /// Decode from a raw instruction word, expanding the `MOVI`/`MVNI`/`FMOV`
    /// vector-immediate into its full value per the `cmode`/`op` table. Mirrors
    /// C# `OpCodeSimdImm`.
    #[must_use]
    pub fn create(inst_name: InstName, address: u64, op_code: u32) -> OpCode {
        let mut simd = OpCodeSimd::decode(inst_name, address, op_code);

        let cmode = (op_code >> 12) & 0xf;
        let op = (op_code >> 29) & 0x1;
        let mode_low = cmode & 1;
        let mode_high = cmode >> 1;

        // The 8-bit immediate is split `abc` (bits 18:16) : `defgh` (bits 9:5).
        let mut imm: i64 = i64::from((op_code >> 5) & 0x1f) | i64::from((op_code >> 11) & 0xe0);

        if mode_high == 0b111 {
            match op | (mode_low << 1) {
                // 64-bit: replicate the byte (abcdefgh -> abcdefgh abcdefgh ...).
                0 => {
                    simd.size = 3;
                    imm = (imm as u64).wrapping_mul(0x0101_0101_0101_0101) as i64;
                }
                // 64-bit `.2D`: expand each immediate bit to a full byte.
                1 => {
                    simd.size = 3;
                    imm = (imm & 0xf0) >> 4 | (imm & 0x0f) << 4;
                    imm = (imm & 0xcc) >> 2 | (imm & 0x33) << 2;
                    imm = (imm & 0xaa) >> 1 | (imm & 0x55) << 1;
                    imm = (imm as u64).wrapping_mul(0x8040_2010_0804_0201) as i64;
                    imm &= 0x8080_8080_8080_8080u64 as i64;
                    imm |= imm >> 4;
                    imm |= imm >> 2;
                    imm |= imm >> 1;
                }
                // 2 x 32-bit FP immediate.
                2 => {
                    simd.size = 0;
                    imm = i64::from(decoder_helper::expand_imm8_to_fp32((imm & 0xff) as u32));
                    imm |= imm << 32;
                }
                // 64-bit FP immediate.
                _ => {
                    simd.size = 1;
                    imm = decoder_helper::expand_imm8_to_fp64((imm & 0xff) as u64) as i64;
                }
            }
        } else if (mode_high & 0b110) == 0b100 {
            // 16-bit shifted immediate.
            simd.size = 1;
            imm <<= (mode_high & 1) << 3;
        } else if (mode_high & 0b100) == 0 {
            // 32-bit shifted immediate.
            simd.size = 2;
            imm <<= mode_high << 3;
        } else if (mode_high & 0b111) == 0b110 {
            // 32-bit shifted immediate, filled with ones.
            simd.size = 2;
            imm = shl_ones(imm, 8 << mode_low);
        } else {
            // 8-bit, no shift.
            simd.size = 0;
        }

        OpCode::SimdImm(Self {
            simd,
            immediate: imm,
        })
    }
}

/// `value << shift`, with the vacated low `shift` bits filled with ones. Mirrors
/// C# `OpCodeSimdImm.ShlOnes` (the fill-with-ones `MVNI`/`ORR` forms).
const fn shl_ones(value: i64, shift: u32) -> i64 {
    if shift == 0 {
        value
    } else {
        (((value as u64) << shift) | (u64::MAX >> (64 - shift))) as i64
    }
}

/// SIMD insert element (INS).
#[derive(Debug, Clone, Copy)]
pub struct OpCodeSimdIns {
    /// SIMD base fields.
    pub simd: OpCodeSimd,
    /// Destination element index.
    pub dst_index: u32,
    /// Source element index (for INS element form).
    pub src_index: u32,
}

impl OpCodeSimdIns {
    /// Decode from a raw instruction word.
    ///
    /// The element size is the log2 of the lowest set bit of `imm5` (mirroring
    /// C# `OpCodeSimdIns`); that size also positions the source/destination
    /// element indices. `imm5 == 0b10000` is the reserved/undefined encoding.
    #[must_use]
    pub const fn create(inst_name: InstName, address: u64, op_code: u32) -> OpCode {
        let mut simd = OpCodeSimd::decode(inst_name, address, op_code);
        let imm5 = (op_code >> 16) & 0x1F;
        let imm4 = (op_code >> 11) & 0xF;

        if imm5 == 0b10000 {
            simd.base.inst_name = InstName::Und;
            return OpCode::SimdIns(Self {
                simd,
                dst_index: 0,
                src_index: 0,
            });
        }

        // Element size from the lowest set bit of imm5 (0 -> B .. 3 -> D); the
        // index fields are then read relative to that size.
        let size = if (imm5 & 1) != 0 {
            0
        } else if (imm5 & 2) != 0 {
            1
        } else if (imm5 & 4) != 0 {
            2
        } else {
            3
        };
        simd.size = size;

        let dst_index = imm5 >> (size + 1);
        let src_index = imm4 >> size;

        OpCode::SimdIns(Self {
            simd,
            dst_index,
            src_index,
        })
    }
}

/// SIMD memory with immediate (SIMD LDR/STR immediate).
#[derive(Debug, Clone, Copy)]
pub struct OpCodeSimdMemImm {
    /// Memory base fields.
    pub mem: OpCodeMem,
    /// Signed immediate offset.
    pub immediate: i64,
    /// Whether writeback is enabled.
    pub wback: bool,
    /// Whether this is post-indexed.
    pub post_idx: bool,
}

impl OpCodeSimdMemImm {
    /// Decode from a raw instruction word.
    #[must_use]
    pub fn create(inst_name: InstName, address: u64, op_code: u32) -> OpCode {
        let mut mem = OpCodeMem::decode(inst_name, address, op_code);
        mem.size = ((op_code >> 30) & 3) | (((op_code >> 23) & 1) << 2);

        let wback_bit = ((op_code >> 24) & 1) == 0;
        let (wback, post_idx, immediate) = if wback_bit {
            let mem_type = (op_code >> 10) & 3;
            let post_idx = mem_type == 1;
            let imm = ((op_code as i32) << 11) >> 23;
            (mem_type == 1 || mem_type == 3, post_idx, i64::from(imm))
        } else {
            let imm = (((op_code >> 10) & 0xFFF) << mem.size) as i32;
            (false, false, i64::from(imm))
        };

        let q = ((op_code >> 30) & 1) != 0;
        mem.base.register_size = if q {
            RegisterSize::Simd128
        } else {
            RegisterSize::Simd64
        };

        let size = mem.size;
        let mut oc = OpCode::SimdMemImm(Self {
            mem,
            immediate,
            wback,
            post_idx,
        });
        // C# `OpCodeSimdMemImm`: `Size |= (opCode >> 21) & 4;` then a `Size > 4`
        // encoding is reserved (`InstDescriptor.Undefined`).
        if size > 4 {
            oc.set_undefined();
        }
        oc
    }
}

/// SIMD literal load (LDR SIMD literal).
#[derive(Debug, Clone, Copy)]
pub struct OpCodeSimdMemLit {
    /// Common fields.
    pub base: OpCodeBase,
    /// Transfer register.
    pub rt: u32,
    /// PC-relative target address.
    pub immediate: i64,
    /// Size (log2 bytes).
    pub size: u32,
    /// Prefetch flag.
    pub prefetch: bool,
}

impl OpCodeSimdMemLit {
    /// Decode from a raw instruction word.
    #[must_use]
    pub const fn create(inst_name: InstName, address: u64, op_code: u32) -> OpCode {
        let opc = (op_code >> 30) & 3;
        let size = 2 + opc;
        let immediate = address as i64 + decoder_helper::decode_imm_s19_2(op_code as i32);

        let mut oc = OpCode::SimdMemLit(Self {
            base: base(inst_name, address, op_code),
            rt: op_code & 0x1F,
            immediate,
            size,
            prefetch: false,
        });
        // `opc == 3` is reserved for the SIMD/FP literal load (C#
        // `OpCodeSimdMemLit` returns `InstDescriptor.Undefined`).
        if opc == 3 {
            oc.set_undefined();
        }
        oc
    }
}

/// SIMD multi-structure load/store (LD1/ST1 multiple).
#[derive(Debug, Clone, Copy)]
pub struct OpCodeSimdMemMs {
    /// SIMD base fields.
    pub simd: OpCodeSimd,
    /// Offset register (for post-indexed).
    pub rm: u32,
    /// Number of sequential registers.
    pub reps: u32,
    /// Number of structure elements.
    pub s_elems: u32,
    /// Whether writeback is enabled.
    pub wback: bool,
}

impl OpCodeSimdMemMs {
    /// Decode from a raw instruction word. Faithful port of C#
    /// `OpCodeSimdMemMs`: `bits[15:12]` select the repeat / structure-element
    /// counts (LD1..4 / ST1..4 multiple), `size` is `bits[11:10]` (the
    /// [`OpCodeSimd`] default reads `bits[23:22]`, which are part of the opcode
    /// here), and the unlisted opcode values plus the `Q=0, D, >1 struct` case
    /// are reserved.
    #[must_use]
    pub const fn create(inst_name: InstName, address: u64, op_code: u32) -> OpCode {
        let mut simd = OpCodeSimd::decode(inst_name, address, op_code);

        let (reps, s_elems, mut undefined) = match (op_code >> 12) & 0xF {
            0b0000 => (1u32, 4u32, false),
            0b0010 => (4, 1, false),
            0b0100 => (1, 3, false),
            0b0110 => (3, 1, false),
            0b0111 => (1, 1, false),
            0b1000 => (1, 2, false),
            0b1010 => (2, 1, false),
            _ => (1, 1, true),
        };

        simd.size = (op_code >> 10) & 3;
        let wback = ((op_code >> 23) & 1) != 0;
        let q = ((op_code >> 30) & 1) != 0;

        // A 64-bit (Q=0) transfer of more than one structure at element size D
        // is reserved.
        if !q && simd.size == 3 && s_elems != 1 {
            undefined = true;
        }

        let mut oc = OpCode::SimdMemMs(Self {
            simd,
            rm: (op_code >> 16) & 0x1F,
            reps,
            s_elems,
            wback,
        });
        if undefined {
            oc.set_undefined();
        }
        oc
    }
}

/// SIMD memory pair (LDP/STP for SIMD).
#[derive(Debug, Clone, Copy)]
pub struct OpCodeSimdMemPair {
    /// Memory base fields.
    pub mem: OpCodeMem,
    /// Second transfer register.
    pub rt2: u32,
    /// Signed offset.
    pub immediate: i64,
    /// Whether writeback is enabled.
    pub wback: bool,
    /// Whether this is post-indexed.
    pub post_idx: bool,
}

impl OpCodeSimdMemPair {
    /// Decode from a raw instruction word.
    #[must_use]
    pub fn create(inst_name: InstName, address: u64, op_code: u32) -> OpCode {
        let mut mem = OpCodeMem::decode(inst_name, address, op_code);
        let opc = (op_code >> 30) & 3;
        mem.size = 2 + opc;

        let idx_mode = (op_code >> 23) & 3;
        let wback = idx_mode != 0 && ((op_code >> 23) & 1) != 0;
        let post_idx = idx_mode == 1;

        let imm7 = ((op_code as i32) << 10) >> 25;
        let immediate = i64::from(imm7) << mem.size;

        OpCode::SimdMemPair(Self {
            mem,
            rt2: (op_code >> 10) & 0x1F,
            immediate,
            wback,
            post_idx,
        })
    }
}

/// SIMD memory with register offset.
#[derive(Debug, Clone, Copy)]
pub struct OpCodeSimdMemReg {
    /// Memory base fields.
    pub mem: OpCodeMem,
    /// Shift amount.
    pub shift: u32,
    /// Offset register.
    pub rm: u32,
    /// Extend type.
    pub int_type: IntType,
}

impl OpCodeSimdMemReg {
    /// Decode from a raw instruction word.
    #[must_use]
    pub fn create(inst_name: InstName, address: u64, op_code: u32) -> OpCode {
        let mut mem = OpCodeMem::decode(inst_name, address, op_code);
        mem.size = ((op_code >> 30) & 3) | (((op_code >> 23) & 1) << 2);

        let s_bit = ((op_code >> 12) & 1) != 0;
        let shift = if s_bit { mem.size } else { 0 };

        let size = mem.size;
        let mut oc = OpCode::SimdMemReg(Self {
            mem,
            shift,
            rm: (op_code >> 16) & 0x1F,
            int_type: IntType::from_raw(((op_code >> 13) & 0x7) as u8).unwrap_or(IntType::UInt8),
        });
        // C# `OpCodeSimdMemReg`: `Size |= (opCode >> 21) & 4;` then a `Size > 4`
        // encoding is reserved (`InstDescriptor.Undefined`).
        if size > 4 {
            oc.set_undefined();
        }
        oc
    }
}

/// SIMD single-structure load/store (LD1/ST1 single element).
#[derive(Debug, Clone, Copy)]
pub struct OpCodeSimdMemSs {
    /// SIMD base fields.
    pub simd: OpCodeSimd,
    /// Offset register.
    pub rm: u32,
    /// Element index.
    pub index: u32,
    /// Number of structure elements.
    pub s_elems: u32,
    /// Whether writeback is enabled.
    pub wback: bool,
    /// Whether this is a replicate-to-all-lanes operation.
    pub replicate: bool,
}

impl OpCodeSimdMemSs {
    /// Decode from a raw instruction word. Faithful port of C#
    /// `OpCodeSimdMemSs`: the lane `index`, structure-element count, element
    /// `size` (the adjusted `scale`), and replicate flag all derive from the
    /// `scale`/`S`/`size`/`Q`/`L` fields, with several reserved encodings.
    #[must_use]
    pub const fn create(inst_name: InstName, address: u64, op_code: u32) -> OpCode {
        let mut simd = OpCodeSimd::decode(inst_name, address, op_code);

        let size = (op_code >> 10) & 3;
        let s = (op_code >> 12) & 1;
        let mut s_elems = (op_code >> 12) & 2;
        let mut scale = (op_code >> 14) & 3;
        let l = (op_code >> 22) & 1;
        let q = (op_code >> 30) & 1;

        s_elems |= (op_code >> 21) & 1;
        s_elems += 1;

        let mut index = (q << 3) | (s << 2) | size;
        let mut replicate = false;
        let mut undefined = false;

        match scale {
            1 => {
                if size & 1 != 0 {
                    undefined = true;
                } else {
                    index >>= 1;
                }
            }
            2 => {
                if (size & 2 != 0) || (size & 1 != 0 && s != 0) {
                    undefined = true;
                } else if size & 1 != 0 {
                    index >>= 3;
                    scale = 3;
                } else {
                    index >>= 2;
                }
            }
            3 => {
                if l == 0 || s != 0 {
                    undefined = true;
                } else {
                    scale = size;
                    replicate = true;
                }
            }
            _ => {}
        }

        simd.size = scale;
        let wback = ((op_code >> 23) & 1) != 0;

        let mut oc = OpCode::SimdMemSs(Self {
            simd,
            rm: (op_code >> 16) & 0x1F,
            index,
            s_elems,
            wback,
            replicate,
        });
        if undefined {
            oc.set_undefined();
        }
        oc
    }
}

/// SIMD register element (vector-by-element).
#[derive(Debug, Clone, Copy)]
pub struct OpCodeSimdRegElem {
    /// SIMD base fields.
    pub simd: OpCodeSimd,
    /// Second source register.
    pub rm: u32,
    /// Element index.
    pub index: u32,
}

impl OpCodeSimdRegElem {
    /// Decode from a raw instruction word.
    #[must_use]
    pub const fn create(inst_name: InstName, address: u64, op_code: u32) -> OpCode {
        let simd = OpCodeSimd::decode(inst_name, address, op_code);

        let size = simd.size;
        let (rm, index) = match size {
            1 => {
                // H (16-bit): Rm is 4-bit (V0..V15), and bit 20 (M) is the
                // low bit of the 3-bit halfword index `H:L:M` (0..=7).
                // Mirrors C# `OpCodeSimdRegElem`.
                let rm = (op_code >> 16) & 0xF;
                let index = ((op_code >> 20) & 3) | ((op_code >> 9) & 4);
                (rm, index)
            }
            2 => {
                // S: index = H:L
                let rm = (op_code >> 16) & 0x1F;
                let h = (op_code >> 11) & 1;
                let l = (op_code >> 21) & 1;
                (rm, (h << 1) | l)
            }
            // B(0)/D(3) element sizes are reserved; marked Undefined below.
            _ => (0, 0),
        };

        let mut oc = OpCode::SimdRegElem(Self { simd, rm, index });
        // C# `OpCodeSimdRegElem`: only element size H(1)/S(2) are valid; the
        // switch's `default` (B/D) is `InstDescriptor.Undefined`.
        if size != 1 && size != 2 {
            oc.set_undefined();
        }
        oc
    }
}

/// SIMD register-element floating-point.
#[derive(Debug, Clone, Copy)]
pub struct OpCodeSimdRegElemF {
    /// SIMD base fields.
    pub simd: OpCodeSimd,
    /// Second source register.
    pub rm: u32,
    /// Element index.
    pub index: u32,
}

impl OpCodeSimdRegElemF {
    /// Decode from a raw instruction word.
    #[must_use]
    pub const fn create(inst_name: InstName, address: u64, op_code: u32) -> OpCode {
        let simd = OpCodeSimd::decode(inst_name, address, op_code);

        let sz_l = (op_code >> 21) & 3;
        let rm = (op_code >> 16) & 0x1F;
        let (index, undefined) = match sz_l {
            // Single (sz=0, L=0): index = H:0 (0 or 2).
            0 => ((op_code >> 10) & 2, false),
            // Single (sz=0, L=1): index = H:1 (1 or 3).
            1 => (((op_code >> 10) & 2) + 1, false),
            // Double (sz=1, L=0): index = H (0 or 1).
            2 => ((op_code >> 11) & 1, false),
            // sz=1, L=1 is reserved (mirrors C# `OpCodeSimdRegElemF`).
            _ => (0, true),
        };

        let mut oc = OpCode::SimdRegElemF(Self { simd, rm, index });
        if undefined {
            oc.set_undefined();
        }
        oc
    }
}

/// SIMD shift with immediate (SHL, SRI, SSHR, USHR, etc.).
#[derive(Debug, Clone, Copy)]
pub struct OpCodeSimdShImm {
    /// SIMD base fields.
    pub simd: OpCodeSimd,
    /// Shift amount.
    pub imm: u32,
}

impl OpCodeSimdShImm {
    /// Decode from a raw instruction word.
    #[must_use]
    pub const fn create(inst_name: InstName, address: u64, op_code: u32) -> OpCode {
        let mut simd = OpCodeSimd::decode(inst_name, address, op_code);
        let imm = (op_code >> 16) & 0x7F;
        // The element size of a shift-immediate form is encoded in `immh` (the
        // top nibble of `imm`), NOT bits[23:22] that `OpCodeSimd::decode` reads:
        // `size` = the highest set bit position of `immh`. Mirrors C#
        // `OpCodeSimdShImm` (`Size = BitUtils.HighestBitSetNibble(Imm >> 3)`).
        // Without this every NEON immediate shift decoded with size 0, so the
        // emitters computed the wrong element width and shift amount.
        let immh = (imm >> 3) & 0xF;
        simd.size = if immh == 0 { 0 } else { immh.ilog2() };
        OpCode::SimdShImm(Self { simd, imm })
    }
}

/// SIMD table lookup (TBL, TBX).
#[derive(Debug, Clone, Copy)]
pub struct OpCodeSimdTbl {
    /// SIMD base fields.
    pub simd: OpCodeSimd,
    /// Second source register.
    pub rm: u32,
    /// Number of source registers (1-4).
    pub len: u32,
}

impl OpCodeSimdTbl {
    /// Decode from a raw instruction word.
    #[must_use]
    pub const fn create(inst_name: InstName, address: u64, op_code: u32) -> OpCode {
        let simd = OpCodeSimd::decode(inst_name, address, op_code);
        OpCode::SimdTbl(Self {
            simd,
            rm: (op_code >> 16) & 0x1F,
            len: ((op_code >> 13) & 0x3) + 1,
        })
    }
}

// ===========================================================================
// Factory function type alias
// ===========================================================================

/// Factory function that decodes a raw opcode into an [`OpCode`].
pub type MakeOp = fn(InstName, u64, u32) -> OpCode;
