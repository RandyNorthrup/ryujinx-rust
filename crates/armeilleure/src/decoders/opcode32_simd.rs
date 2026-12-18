// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! ARM32 SIMD/VFP instruction opcode types.
//!
//! These types decode NEON (Advanced SIMD) and VFP instructions. They are
//! shared between A32 (ARM mode) and T32 (Thumb mode), using the `is_thumb`
//! flag in the base to differentiate bit field positions.
//!
//! Corresponds to the C# `OpCode32Simd*` class hierarchy.

#![allow(clippy::cast_possible_wrap)]
#![allow(clippy::cast_sign_loss)]
#![allow(clippy::cast_possible_truncation)]
#![allow(clippy::similar_names)]
#![allow(clippy::struct_excessive_bools)]
#![allow(missing_docs)]

use super::condition::Condition;
use super::decoder_helper::{DecoderHelper, vector_arguments_invalid};
use super::inst_name::InstName;
use super::opcode32::OpCode32Base;
use super::register_size::RegisterSize;

// ---------------------------------------------------------------------------
// Base helpers
// ---------------------------------------------------------------------------

/// Create an A32-mode base (condition from bits [31:28]).
const fn base32(inst_name: InstName, address: u64, op_code: u32, is_thumb: bool) -> OpCode32Base {
    OpCode32Base {
        address,
        raw_op_code: op_code,
        inst_name,
        cond: if is_thumb {
            Condition::Al
        } else {
            Condition::from_raw_truncate((op_code >> 28) as u8)
        },
        is_thumb,
    }
}

/// Mark instruction as undefined.
const fn undefined_base(address: u64, op_code: u32, is_thumb: bool) -> OpCode32Base {
    OpCode32Base {
        address,
        raw_op_code: op_code,
        inst_name: InstName::Und,
        cond: Condition::Al,
        is_thumb,
    }
}

// ---------------------------------------------------------------------------
// Helper: SIMD immediate decode (cMode, op, imm8 -> immediate, size)
// ---------------------------------------------------------------------------

/// Decode NEON modified immediate value and element size.
///
/// Corresponds to `OpCodeSimdHelper.GetSimdImmediateAndSize`.
fn get_simd_immediate_and_size(c_mode: u32, op: u32, imm: i64) -> (i64, u32) {
    let imm8 = imm & 0xFF;

    match c_mode >> 1 {
        0 => {
            // 32-bit, imm8 at [7:0]
            (imm8, 2)
        }
        1 => {
            // 32-bit, imm8 at [15:8]
            (imm8 << 8, 2)
        }
        2 => {
            // 32-bit, imm8 at [23:16]
            (imm8 << 16, 2)
        }
        3 => {
            // 32-bit, imm8 at [31:24]
            (imm8 << 24, 2)
        }
        4 => {
            // 16-bit, imm8 at [7:0]
            (imm8, 1)
        }
        5 => {
            // 16-bit, imm8 at [15:8]
            (imm8 << 8, 1)
        }
        6 => {
            if (c_mode & 1) == 0 {
                // 32-bit, (imm8 << 8) | 0xFF
                ((imm8 << 8) | 0xFF, 2)
            } else {
                // 32-bit, (imm8 << 16) | 0xFFFF
                ((imm8 << 16) | 0xFFFF, 2)
            }
        }
        7 => match op | ((c_mode & 1) << 1) {
            0 => {
                // cmode=1110, op=0: 8-bit immediate (`VMOV.I8`).
                (imm8, 0)
            }
            1 => {
                // cmode=1110, op=1: 64-bit immediate (`VMOV.I64`), replicate each bit to a byte.
                let mut result: i64 = 0;
                for i in 0..8 {
                    if (imm8 >> i) & 1 != 0 {
                        result |= 0xFF_i64 << (i * 8);
                    }
                }
                (result, 3)
            }
            2 => {
                // cmode=1111, op=0: 32-bit float immediate (`VMOV.F32`).
                let a = ((imm8 >> 7) & 1) as u32;
                let b = ((imm8 >> 6) & 1) as u32;
                let c_d_e_f_g_h = (imm8 & 0x3F) as u32;
                let float_bits = (a << 31)
                    | ((1 - b) << 30)
                    | (if b != 0 { 0x1F << 25 } else { 0 })
                    | (c_d_e_f_g_h << 19);
                (i64::from(float_bits as i32), 2)
            }
            _ => {
                // Undefined for cmode=1111, op=1.
                (0, 0)
            }
        },
        _ => (0, 0),
    }
}

// ---------------------------------------------------------------------------
// OpCode32Simd enum
// ---------------------------------------------------------------------------

/// Decoded ARM32 SIMD/VFP instruction.
#[derive(Debug, Clone, Copy)]
pub enum OpCode32Simd {
    /// Undefined.
    Undefined(OpCode32Base),
    /// Vector SIMD (base Opc/Q/F/U pattern).
    Simd(OpCode32SimdData),
    /// Vector SIMD with Vn register.
    SimdReg(OpCode32SimdRegData),
    /// Vector binary (forced 64-bit element size).
    SimdBinary(OpCode32SimdRegData),
    /// Vector extract.
    SimdExt(OpCode32SimdExtData),
    /// Vector compare against zero.
    SimdCmpZ(OpCode32SimdData),
    /// Vector shift by immediate.
    SimdShImm(OpCode32SimdShImmData),
    /// Vector shift immediate long.
    SimdShImmLong(OpCode32SimdShImmData),
    /// Vector shift immediate narrow.
    SimdShImmNarrow(OpCode32SimdShImmData),
    /// Vector duplicate from GP register.
    SimdDupGp(OpCode32SimdDupGpData),
    /// Vector duplicate element.
    SimdDupElem(OpCode32SimdDupElemData),
    /// Vector register-element operation.
    SimdRegElem(OpCode32SimdRegElemData),
    /// Vector register-element long operation.
    SimdRegElemLong(OpCode32SimdRegElemData),
    /// Vector register long operation.
    SimdRegLong(OpCode32SimdRegLongData),
    /// Vector register wide operation.
    SimdRegWide(OpCode32SimdRegData),
    /// Move to/from GP-double.
    SimdMovGpDouble(OpCode32SimdMovGpDoubleData),
    /// Move to/from GP-element.
    SimdMovGpElem(OpCode32SimdMovGpElemData),
    /// Move to/from GP single.
    SimdMovGp(OpCode32SimdMovGpData),
    /// SIMD single-element memory.
    SimdMemSingle(OpCode32SimdMemSingleData),
    /// SIMD multiple-element memory.
    SimdMemMult(OpCode32SimdMemMultData),
    /// SIMD pair memory.
    SimdMemPair(OpCode32SimdMemPairData),
    /// SIMD memory with immediate.
    SimdMemImm(OpCode32SimdMemImmData),
    /// Table lookup (VTBL/VTBX).
    SimdTbl(OpCode32SimdTblData),
    /// Square root/reciprocal estimate.
    SimdSqrte(OpCode32SimdData),
    /// Special register transfer (VMRS/VMSR).
    SimdSpecial(OpCode32SimdSpecialData),
    /// SIMD select (VSEL).
    SimdSel(OpCode32SimdSelData),
    /// Scalar VFP operation.
    SimdS(OpCode32SimdSData),
    /// Scalar VFP with Vn register.
    SimdRegS(OpCode32SimdRegSData),
    /// Scalar convert float/int.
    SimdCvtFI(OpCode32SimdCvtFIData),
    /// Convert half-precision top/bottom.
    SimdCvtTB(OpCode32SimdCvtTBData),
    /// Convert float/fixed.
    SimdCvtFFixed(OpCode32SimdCvtFFixedData),
    /// SIMD immediate.
    SimdImm(OpCode32SimdImmData),
    /// SIMD immediate 4+4 (VFP float const).
    SimdImm44(OpCode32SimdImm44Data),
    /// SIMD long with U flag.
    SimdLong(OpCode32SimdLongData),
    /// SIMD reverse.
    SimdRev(OpCode32SimdRevData),
    /// SIMD move narrow.
    SimdMovn(OpCode32SimdData),
}

impl OpCode32Simd {
    /// Get the base fields.
    #[must_use]
    pub const fn base(&self) -> &OpCode32Base {
        match self {
            Self::Undefined(b) => b,
            Self::Simd(v) | Self::SimdCmpZ(v) | Self::SimdSqrte(v) | Self::SimdMovn(v) => &v.base,
            Self::SimdReg(v) | Self::SimdBinary(v) | Self::SimdRegWide(v) => &v.simd.base,
            Self::SimdExt(v) => &v.simd_reg.simd.base,
            Self::SimdShImm(v) | Self::SimdShImmLong(v) | Self::SimdShImmNarrow(v) => &v.base,
            Self::SimdDupGp(v) => &v.base,
            Self::SimdDupElem(v) => &v.base,
            Self::SimdRegElem(v) | Self::SimdRegElemLong(v) => &v.simd_reg.simd.base,
            Self::SimdRegLong(v) => &v.simd_reg.simd.base,
            Self::SimdMovGpDouble(v) => &v.base,
            Self::SimdMovGpElem(v) => &v.base,
            Self::SimdMovGp(v) => &v.base,
            Self::SimdMemSingle(v) => &v.base,
            Self::SimdMemMult(v) => &v.base,
            Self::SimdMemPair(v) => &v.base,
            Self::SimdMemImm(v) => &v.base,
            Self::SimdTbl(v) => &v.simd_reg.simd.base,
            Self::SimdSpecial(v) => &v.base,
            Self::SimdSel(v) => &v.simd_reg_s.simd_s.base,
            Self::SimdS(v) => &v.base,
            Self::SimdRegS(v) => &v.simd_s.base,
            Self::SimdCvtFI(v) => &v.simd_s.base,
            Self::SimdCvtTB(v) => &v.base,
            Self::SimdCvtFFixed(v) => &v.simd.base,
            Self::SimdImm(v) => &v.base,
            Self::SimdImm44(v) => &v.base,
            Self::SimdLong(v) => &v.base,
            Self::SimdRev(v) => &v.base,
        }
    }

    /// Instruction name.
    #[must_use]
    pub const fn inst_name(&self) -> InstName {
        self.base().inst_name
    }
}

/// Factory function type for SIMD opcodes (takes `is_thumb` parameter).
pub type MakeOpSimd32 = fn(InstName, u64, u32, bool) -> OpCode32Simd;

// ---------------------------------------------------------------------------
// Shared data structs
// ---------------------------------------------------------------------------

/// Vector SIMD base fields (Opc/Q/F/U pattern).
///
/// Corresponds to `OpCode32Simd` (which extends `OpCode32SimdBase`).
#[derive(Debug, Clone, Copy)]
pub struct OpCode32SimdData {
    pub base: OpCode32Base,
    pub vd: u32,
    pub vm: u32,
    pub size: u32,
    pub opc: u32,
    pub q: bool,
    pub f: bool,
    pub u_flag: bool,
    pub register_size: RegisterSize,
}

impl OpCode32SimdData {
    const fn decode(inst_name: InstName, address: u64, op_code: u32, is_thumb: bool) -> Self {
        let q = ((op_code >> 6) & 1) != 0;
        Self {
            base: base32(inst_name, address, op_code, is_thumb),
            vd: ((op_code >> 18) & 0x10) | ((op_code >> 12) & 0xF),
            vm: ((op_code >> 1) & 0x10) | (op_code & 0xF),
            size: (op_code >> 20) & 3,
            opc: (op_code >> 7) & 3,
            q,
            f: ((op_code >> 10) & 1) != 0,
            u_flag: ((op_code >> (if is_thumb { 28 } else { 24 })) & 1) != 0,
            register_size: if q {
                RegisterSize::Simd128
            } else {
                RegisterSize::Simd64
            },
        }
    }

    /// Create as `OpCode32Simd::Simd`.
    #[must_use]
    pub fn create(inst_name: InstName, address: u64, op_code: u32, is_thumb: bool) -> OpCode32Simd {
        let data = Self::decode(inst_name, address, op_code, is_thumb);
        if vector_arguments_invalid(data.q, &[data.vd as i32, data.vm as i32]) {
            return OpCode32Simd::Undefined(undefined_base(address, op_code, is_thumb));
        }
        OpCode32Simd::Simd(data)
    }
}

/// Vector SIMD with Vn register.
#[derive(Debug, Clone, Copy)]
pub struct OpCode32SimdRegData {
    pub simd: OpCode32SimdData,
    pub vn: u32,
}

impl OpCode32SimdRegData {
    const fn decode(inst_name: InstName, address: u64, op_code: u32, is_thumb: bool) -> Self {
        let simd = OpCode32SimdData::decode(inst_name, address, op_code, is_thumb);
        let vn = ((op_code >> 3) & 0x10) | ((op_code >> 16) & 0xF);
        Self { simd, vn }
    }

    /// Create as `OpCode32Simd::SimdReg`.
    #[must_use]
    pub fn create(inst_name: InstName, address: u64, op_code: u32, is_thumb: bool) -> OpCode32Simd {
        let data = Self::decode(inst_name, address, op_code, is_thumb);
        if vector_arguments_invalid(
            data.simd.q,
            &[data.simd.vd as i32, data.simd.vm as i32, data.vn as i32],
        ) {
            return OpCode32Simd::Undefined(undefined_base(address, op_code, is_thumb));
        }
        OpCode32Simd::SimdReg(data)
    }

    /// Create as `OpCode32Simd::SimdBinary` (forced 64-bit).
    #[must_use]
    pub fn create_binary(
        inst_name: InstName,
        address: u64,
        op_code: u32,
        is_thumb: bool,
    ) -> OpCode32Simd {
        let mut data = Self::decode(inst_name, address, op_code, is_thumb);
        data.simd.size = 3;
        if vector_arguments_invalid(
            data.simd.q,
            &[data.simd.vd as i32, data.simd.vm as i32, data.vn as i32],
        ) {
            return OpCode32Simd::Undefined(undefined_base(address, op_code, is_thumb));
        }
        OpCode32Simd::SimdBinary(data)
    }

    /// Create as `OpCode32Simd::SimdRegWide` (forced 64-bit lane).
    #[must_use]
    pub fn create_wide(
        inst_name: InstName,
        address: u64,
        op_code: u32,
        is_thumb: bool,
    ) -> OpCode32Simd {
        let mut data = Self::decode(inst_name, address, op_code, is_thumb);
        data.simd.q = false;
        data.simd.register_size = RegisterSize::Simd64;
        if vector_arguments_invalid(true, &[data.simd.vd as i32, data.vn as i32]) {
            return OpCode32Simd::Undefined(undefined_base(address, op_code, is_thumb));
        }
        OpCode32Simd::SimdRegWide(data)
    }
}

// ---------------------------------------------------------------------------
// SimdExt
// ---------------------------------------------------------------------------

/// Vector extract data.
#[derive(Debug, Clone, Copy)]
pub struct OpCode32SimdExtData {
    pub simd_reg: OpCode32SimdRegData,
    pub immediate: u32,
}

impl OpCode32SimdExtData {
    /// Create as `OpCode32Simd::SimdExt`.
    #[must_use]
    pub fn create(inst_name: InstName, address: u64, op_code: u32, is_thumb: bool) -> OpCode32Simd {
        let mut simd_reg = OpCode32SimdRegData::decode(inst_name, address, op_code, is_thumb);
        let immediate = (op_code >> 8) & 0xF;
        simd_reg.simd.size = 0;
        if vector_arguments_invalid(
            simd_reg.simd.q,
            &[
                simd_reg.simd.vd as i32,
                simd_reg.simd.vm as i32,
                simd_reg.vn as i32,
            ],
        ) || (!simd_reg.simd.q && immediate > 7)
        {
            return OpCode32Simd::Undefined(undefined_base(address, op_code, is_thumb));
        }
        OpCode32Simd::SimdExt(Self {
            simd_reg,
            immediate,
        })
    }
}

// ---------------------------------------------------------------------------
// SimdCmpZ
// ---------------------------------------------------------------------------

impl OpCode32SimdData {
    /// Create as `OpCode32Simd::SimdCmpZ` (size from `[19:18]`).
    #[must_use]
    pub fn create_cmp_z(
        inst_name: InstName,
        address: u64,
        op_code: u32,
        is_thumb: bool,
    ) -> OpCode32Simd {
        let mut data = Self::decode(inst_name, address, op_code, is_thumb);
        data.size = (op_code >> 18) & 3;
        if vector_arguments_invalid(data.q, &[data.vd as i32, data.vm as i32]) {
            return OpCode32Simd::Undefined(undefined_base(address, op_code, is_thumb));
        }
        OpCode32Simd::SimdCmpZ(data)
    }

    /// Create as `OpCode32Simd::SimdSqrte` (size/F from different bits).
    #[must_use]
    pub fn create_sqrte(
        inst_name: InstName,
        address: u64,
        op_code: u32,
        is_thumb: bool,
    ) -> OpCode32Simd {
        let mut data = Self::decode(inst_name, address, op_code, is_thumb);
        data.size = (op_code >> 18) & 3;
        data.f = ((op_code >> 8) & 1) != 0;
        if vector_arguments_invalid(data.q, &[data.vd as i32, data.vm as i32]) {
            return OpCode32Simd::Undefined(undefined_base(address, op_code, is_thumb));
        }
        OpCode32Simd::SimdSqrte(data)
    }

    /// Create as `OpCode32Simd::SimdMovn` (size from `[19:18]`).
    #[must_use]
    pub const fn create_movn(
        inst_name: InstName,
        address: u64,
        op_code: u32,
        is_thumb: bool,
    ) -> OpCode32Simd {
        let mut data = Self::decode(inst_name, address, op_code, is_thumb);
        data.size = (op_code >> 18) & 3;
        OpCode32Simd::SimdMovn(data)
    }
}

// ---------------------------------------------------------------------------
// SimdShImm
// ---------------------------------------------------------------------------

/// Vector shift by immediate data.
#[derive(Debug, Clone, Copy)]
pub struct OpCode32SimdShImmData {
    pub base: OpCode32Base,
    pub vd: u32,
    pub vm: u32,
    pub size: u32,
    pub opc: u32,
    pub q: bool,
    pub f: bool,
    pub u_flag: bool,
    pub register_size: RegisterSize,
    pub shift: i32,
}

impl OpCode32SimdShImmData {
    const fn decode(
        inst_name: InstName,
        address: u64,
        op_code: u32,
        is_thumb: bool,
    ) -> Option<Self> {
        let simd = OpCode32SimdData::decode(inst_name, address, op_code, is_thumb);
        let imm6 = (op_code >> 16) & 0x3F;
        let limm6 = ((op_code >> 1) & 0x40) | imm6;

        let (size, shift) = if (limm6 & 0x40) == 0b0100_0000 {
            (3, imm6 as i32)
        } else if (limm6 & 0x60) == 0b0010_0000 {
            (2, imm6 as i32 - 32)
        } else if (limm6 & 0x70) == 0b0001_0000 {
            (1, imm6 as i32 - 16)
        } else if (limm6 & 0x78) == 0b0000_1000 {
            (0, imm6 as i32 - 8)
        } else {
            return None;
        };

        Some(Self {
            base: simd.base,
            vd: simd.vd,
            vm: simd.vm,
            size,
            opc: simd.opc,
            q: simd.q,
            f: simd.f,
            u_flag: simd.u_flag,
            register_size: simd.register_size,
            shift,
        })
    }

    /// Create as `OpCode32Simd::SimdShImm`.
    #[must_use]
    pub fn create(inst_name: InstName, address: u64, op_code: u32, is_thumb: bool) -> OpCode32Simd {
        let Some(data) = Self::decode(inst_name, address, op_code, is_thumb) else {
            return OpCode32Simd::Undefined(undefined_base(address, op_code, is_thumb));
        };
        if vector_arguments_invalid(data.q, &[data.vd as i32, data.vm as i32]) {
            return OpCode32Simd::Undefined(undefined_base(address, op_code, is_thumb));
        }
        OpCode32Simd::SimdShImm(data)
    }

    /// Create as `OpCode32Simd::SimdShImmLong` (forced Simd64).
    #[must_use]
    pub fn create_long(
        inst_name: InstName,
        address: u64,
        op_code: u32,
        is_thumb: bool,
    ) -> OpCode32Simd {
        let simd = OpCode32SimdData::decode(inst_name, address, op_code, is_thumb);
        let imm6 = (op_code >> 16) & 0x3F;

        let (size, shift) = if (imm6 & 0x20) == 0b10_0000 {
            (2, imm6 as i32 - 32)
        } else if (imm6 & 0x30) == 0b01_0000 {
            (1, imm6 as i32 - 16)
        } else if (imm6 & 0x38) == 0b00_1000 {
            (0, imm6 as i32 - 8)
        } else {
            return OpCode32Simd::Undefined(undefined_base(address, op_code, is_thumb));
        };

        let data = Self {
            base: simd.base,
            vd: simd.vd,
            vm: simd.vm,
            size,
            opc: simd.opc,
            q: false,
            f: simd.f,
            u_flag: simd.u_flag,
            register_size: RegisterSize::Simd64,
            shift,
        };

        if vector_arguments_invalid(true, &[data.vd as i32]) {
            return OpCode32Simd::Undefined(undefined_base(address, op_code, is_thumb));
        }
        OpCode32Simd::SimdShImmLong(data)
    }

    /// Create as `OpCode32Simd::SimdShImmNarrow` (same decode as `ShImm`).
    #[must_use]
    pub const fn create_narrow(
        inst_name: InstName,
        address: u64,
        op_code: u32,
        is_thumb: bool,
    ) -> OpCode32Simd {
        let Some(data) = Self::decode(inst_name, address, op_code, is_thumb) else {
            return OpCode32Simd::Undefined(undefined_base(address, op_code, is_thumb));
        };
        OpCode32Simd::SimdShImmNarrow(data)
    }
}

// ---------------------------------------------------------------------------
// SimdDupGp
// ---------------------------------------------------------------------------

/// Duplicate from GP register.
#[derive(Debug, Clone, Copy)]
pub struct OpCode32SimdDupGpData {
    pub base: OpCode32Base,
    pub size: i32,
    pub vd: u32,
    pub rt: u32,
    pub q: bool,
    pub register_size: RegisterSize,
}

impl OpCode32SimdDupGpData {
    /// Create as `OpCode32Simd::SimdDupGp`.
    #[must_use]
    pub fn create(inst_name: InstName, address: u64, op_code: u32, is_thumb: bool) -> OpCode32Simd {
        let b = base32(inst_name, address, op_code, is_thumb);
        // Size = 2 - (B:E): B = bit[21]>>1, E = bit[5]
        let be_field = ((op_code >> 21) & 2) | ((op_code >> 5) & 1);
        let size = 2 - be_field as i32;
        if size == -1 {
            return OpCode32Simd::Undefined(undefined_base(address, op_code, is_thumb));
        }

        let q = ((op_code >> 21) & 1) != 0;
        let register_size = if q {
            RegisterSize::Simd128
        } else {
            RegisterSize::Simd64
        };
        let vd = ((op_code >> 3) & 0x10) | ((op_code >> 16) & 0xF);
        let rt = (op_code >> 12) & 0xF;

        if vector_arguments_invalid(q, &[vd as i32]) {
            return OpCode32Simd::Undefined(undefined_base(address, op_code, is_thumb));
        }

        OpCode32Simd::SimdDupGp(Self {
            base: b,
            size,
            vd,
            rt,
            q,
            register_size,
        })
    }
}

// ---------------------------------------------------------------------------
// SimdDupElem
// ---------------------------------------------------------------------------

/// Duplicate element.
#[derive(Debug, Clone, Copy)]
pub struct OpCode32SimdDupElemData {
    pub base: OpCode32Base,
    pub vd: u32,
    pub vm: u32,
    pub size: u32,
    pub q: bool,
    pub register_size: RegisterSize,
    pub index: u32,
}

impl OpCode32SimdDupElemData {
    /// Create as `OpCode32Simd::SimdDupElem`.
    #[must_use]
    pub fn create(inst_name: InstName, address: u64, op_code: u32, is_thumb: bool) -> OpCode32Simd {
        let simd = OpCode32SimdData::decode(inst_name, address, op_code, is_thumb);
        let opc = (op_code >> 16) & 0xF;

        let (size, index) = if (opc & 1) == 1 {
            (0u32, (opc >> 1) & 7)
        } else if (opc & 3) == 0b10 {
            (1, (opc >> 2) & 3)
        } else if (opc & 7) == 0b100 {
            (2, (opc >> 3) & 1)
        } else {
            return OpCode32Simd::Undefined(undefined_base(address, op_code, is_thumb));
        };

        let vd = ((op_code >> 18) & 0x10) | ((op_code >> 12) & 0xF);
        let vm = ((op_code >> 1) & 0x10) | (op_code & 0xF);

        if vector_arguments_invalid(simd.q, &[vd as i32]) {
            return OpCode32Simd::Undefined(undefined_base(address, op_code, is_thumb));
        }

        OpCode32Simd::SimdDupElem(Self {
            base: simd.base,
            vd,
            vm,
            size,
            q: simd.q,
            register_size: simd.register_size,
            index,
        })
    }
}

// ---------------------------------------------------------------------------
// SimdRegElem
// ---------------------------------------------------------------------------

/// Register-element operation data.
#[derive(Debug, Clone, Copy)]
pub struct OpCode32SimdRegElemData {
    pub simd_reg: OpCode32SimdRegData,
}

impl OpCode32SimdRegElemData {
    const fn decode(
        inst_name: InstName,
        address: u64,
        op_code: u32,
        is_thumb: bool,
    ) -> (Self, bool) {
        let mut simd_reg = OpCode32SimdRegData::decode(inst_name, address, op_code, is_thumb);

        simd_reg.simd.q = ((op_code >> (if is_thumb { 28 } else { 24 })) & 1) != 0;
        simd_reg.simd.f = ((op_code >> 8) & 1) != 0;
        simd_reg.simd.size = (op_code >> 20) & 3;
        simd_reg.simd.register_size = if simd_reg.simd.q {
            RegisterSize::Simd128
        } else {
            RegisterSize::Simd64
        };

        // Vm extraction depends on size
        if simd_reg.simd.size == 1 {
            simd_reg.simd.vm =
                ((op_code >> 3) & 1) | ((op_code >> 4) & 2) | ((op_code << 2) & 0x1C);
        } else {
            simd_reg.simd.vm = ((op_code >> 5) & 1) | ((op_code << 1) & 0x1E);
        }

        let invalid = simd_reg.simd.size == 0 || (simd_reg.simd.size == 1 && simd_reg.simd.f);
        (Self { simd_reg }, invalid)
    }

    /// Create as `OpCode32Simd::SimdRegElem`.
    #[must_use]
    pub fn create(inst_name: InstName, address: u64, op_code: u32, is_thumb: bool) -> OpCode32Simd {
        let (data, invalid) = Self::decode(inst_name, address, op_code, is_thumb);
        if invalid
            || vector_arguments_invalid(
                data.simd_reg.simd.q,
                &[data.simd_reg.simd.vd as i32, data.simd_reg.vn as i32],
            )
        {
            return OpCode32Simd::Undefined(undefined_base(address, op_code, is_thumb));
        }
        OpCode32Simd::SimdRegElem(data)
    }

    /// Create as `OpCode32Simd::SimdRegElemLong`.
    #[must_use]
    pub const fn create_long(
        inst_name: InstName,
        address: u64,
        op_code: u32,
        is_thumb: bool,
    ) -> OpCode32Simd {
        let (mut data, _) = Self::decode(inst_name, address, op_code, is_thumb);
        data.simd_reg.simd.q = false;
        data.simd_reg.simd.f = false;
        data.simd_reg.simd.register_size = RegisterSize::Simd64;
        if data.simd_reg.simd.size == 0 {
            return OpCode32Simd::Undefined(undefined_base(address, op_code, is_thumb));
        }
        OpCode32Simd::SimdRegElemLong(data)
    }
}

// ---------------------------------------------------------------------------
// SimdRegLong
// ---------------------------------------------------------------------------

/// Register long operation data (with Polynomial flag).
#[derive(Debug, Clone, Copy)]
pub struct OpCode32SimdRegLongData {
    pub simd_reg: OpCode32SimdRegData,
    pub polynomial: bool,
}

impl OpCode32SimdRegLongData {
    /// Create as `OpCode32Simd::SimdRegLong`.
    #[must_use]
    pub fn create(inst_name: InstName, address: u64, op_code: u32, is_thumb: bool) -> OpCode32Simd {
        let mut data = OpCode32SimdRegData::decode(inst_name, address, op_code, is_thumb);
        data.simd.q = false;
        data.simd.register_size = RegisterSize::Simd64;
        let polynomial = ((op_code >> 9) & 1) != 0;
        if vector_arguments_invalid(true, &[data.simd.vd as i32]) {
            return OpCode32Simd::Undefined(undefined_base(address, op_code, is_thumb));
        }
        OpCode32Simd::SimdRegLong(Self {
            simd_reg: data,
            polynomial,
        })
    }
}

// ---------------------------------------------------------------------------
// SimdMovGpDouble
// ---------------------------------------------------------------------------

/// Move GP-double data.
#[derive(Debug, Clone, Copy)]
pub struct OpCode32SimdMovGpDoubleData {
    pub base: OpCode32Base,
    pub vm: u32,
    pub rt: u32,
    pub rt2: u32,
    pub op: u32,
}

impl OpCode32SimdMovGpDoubleData {
    /// Create as `OpCode32Simd::SimdMovGpDouble`.
    #[must_use]
    pub const fn create(
        inst_name: InstName,
        address: u64,
        op_code: u32,
        is_thumb: bool,
    ) -> OpCode32Simd {
        let b = base32(inst_name, address, op_code, is_thumb);
        let op = (op_code >> 20) & 1;
        let rt = (op_code >> 12) & 0xF;
        let rt2 = (op_code >> 16) & 0xF;

        let single = (op_code & (1 << 8)) == 0;
        let vm = if single {
            ((op_code >> 5) & 1) | ((op_code << 1) & 0x1E)
        } else {
            ((op_code >> 1) & 0x10) | (op_code & 0xF)
        };

        OpCode32Simd::SimdMovGpDouble(Self {
            base: b,
            vm,
            rt,
            rt2,
            op,
        })
    }
}

// ---------------------------------------------------------------------------
// SimdMovGpElem
// ---------------------------------------------------------------------------

/// Move GP-element data.
#[derive(Debug, Clone, Copy)]
pub struct OpCode32SimdMovGpElemData {
    pub base: OpCode32Base,
    pub vd: u32,
    pub rt: u32,
    pub op: u32,
    pub u_flag: bool,
    pub size: u32,
    pub index: u32,
}

impl OpCode32SimdMovGpElemData {
    /// Create as `OpCode32Simd::SimdMovGpElem`.
    #[must_use]
    pub const fn create(
        inst_name: InstName,
        address: u64,
        op_code: u32,
        is_thumb: bool,
    ) -> OpCode32Simd {
        let b = base32(inst_name, address, op_code, is_thumb);
        let op = (op_code >> 20) & 1;
        let u_flag = ((op_code >> 23) & 1) != 0;

        let opc =
            (((op_code >> 23) & 1) << 4) | (((op_code >> 21) & 3) << 2) | ((op_code >> 5) & 3);

        let (size, index) = if (opc & 0b0_1000) == 0b0_1000 {
            (0u32, opc & 7)
        } else if (opc & 0b0_1001) == 0b0_0001 {
            (1, (opc >> 1) & 3)
        } else if (opc & 0b1_1011) == 0 {
            (2, (opc >> 2) & 1)
        } else {
            return OpCode32Simd::Undefined(undefined_base(address, op_code, is_thumb));
        };

        let vd = ((op_code >> 3) & 0x10) | ((op_code >> 16) & 0xF);
        let rt = (op_code >> 12) & 0xF;

        OpCode32Simd::SimdMovGpElem(Self {
            base: b,
            vd,
            rt,
            op,
            u_flag,
            size,
            index,
        })
    }
}

// ---------------------------------------------------------------------------
// SimdMovGp
// ---------------------------------------------------------------------------

/// Move GP single data.
#[derive(Debug, Clone, Copy)]
pub struct OpCode32SimdMovGpData {
    pub base: OpCode32Base,
    pub vn: u32,
    pub rt: u32,
    pub op: u32,
    pub opc1: u32,
    pub opc2: u32,
}

impl OpCode32SimdMovGpData {
    /// Create as `OpCode32Simd::SimdMovGp`.
    #[must_use]
    pub const fn create(
        inst_name: InstName,
        address: u64,
        op_code: u32,
        is_thumb: bool,
    ) -> OpCode32Simd {
        let b = base32(inst_name, address, op_code, is_thumb);
        OpCode32Simd::SimdMovGp(Self {
            base: b,
            op: (op_code >> 20) & 1,
            opc1: (op_code >> 21) & 3,
            opc2: (op_code >> 5) & 3,
            vn: ((op_code >> 7) & 1) | ((op_code >> 15) & 0x1E),
            rt: (op_code >> 12) & 0xF,
        })
    }
}

// ---------------------------------------------------------------------------
// SimdMemSingle
// ---------------------------------------------------------------------------

/// SIMD single-element memory data.
#[derive(Debug, Clone, Copy)]
pub struct OpCode32SimdMemSingleData {
    pub base: OpCode32Base,
    pub vd: u32,
    pub rn: u32,
    pub rm: u32,
    pub index_align: u32,
    pub index: u32,
    pub w_back: bool,
    pub register_index: bool,
    pub size: u32,
    pub replicate: bool,
    pub increment: u32,
}

/// `AArch32` PC register index.
const PC_REG: u32 = 15;
/// `AArch32` SP register index.
const SP_REG: u32 = 13;

impl OpCode32SimdMemSingleData {
    /// Create as `OpCode32Simd::SimdMemSingle`.
    #[must_use]
    pub const fn create(
        inst_name: InstName,
        address: u64,
        op_code: u32,
        is_thumb: bool,
    ) -> OpCode32Simd {
        let b = base32(inst_name, address, op_code, is_thumb);
        let vd = ((op_code >> 18) & 0x10) | ((op_code >> 12) & 0xF);
        let index_align = (op_code >> 4) & 0xF;
        let size_field = (op_code >> 10) & 3;
        let replicate = size_field == 3;
        let (size, increment, index) = if replicate {
            let s = (op_code >> 6) & 3;
            let inc = ((op_code >> 5) & 1) + 1;
            (s, inc, 0u32)
        } else {
            let inc = if ((index_align >> size_field) & 1) == 0 {
                1
            } else {
                2
            };
            let idx = index_align >> (1 + size_field);
            (size_field, inc, idx)
        };

        let rm = op_code & 0xF;
        let rn = (op_code >> 16) & 0xF;
        let w_back = rm != PC_REG;
        let register_index = rm != PC_REG && rm != SP_REG;

        OpCode32Simd::SimdMemSingle(Self {
            base: b,
            vd,
            rn,
            rm,
            index_align,
            index,
            w_back,
            register_index,
            size,
            replicate,
            increment,
        })
    }
}

// ---------------------------------------------------------------------------
// SimdMemMult
// ---------------------------------------------------------------------------

/// SIMD multiple-element memory data.
#[derive(Debug, Clone, Copy)]
pub struct OpCode32SimdMemMultData {
    pub base: OpCode32Base,
    pub rn: u32,
    pub vd: u32,
    pub register_range: u32,
    pub offset: i32,
    pub post_offset: i32,
    pub is_load: bool,
    pub double_width: bool,
    pub add: bool,
}

impl OpCode32SimdMemMultData {
    /// Create as `OpCode32Simd::SimdMemMult`.
    #[must_use]
    pub const fn create(
        inst_name: InstName,
        address: u64,
        op_code: u32,
        is_thumb: bool,
    ) -> OpCode32Simd {
        let b = base32(inst_name, address, op_code, is_thumb);
        let rn = (op_code >> 16) & 0xF;
        let is_load = (op_code & (1 << 20)) != 0;
        let w = (op_code & (1 << 21)) != 0;
        let u = (op_code & (1 << 23)) != 0;
        let p = (op_code & (1 << 24)) != 0;

        if p == u && w {
            return OpCode32Simd::Undefined(undefined_base(address, op_code, is_thumb));
        }

        let double_width = (op_code & (1 << 8)) != 0;
        let vd = if double_width {
            ((op_code >> 18) & 0x10) | ((op_code >> 12) & 0xF)
        } else {
            ((op_code >> 22) & 1) | ((op_code >> 11) & 0x1E)
        };

        let register_range = op_code & 0xFF;
        let regs_size = (register_range * 4) as i32;

        let mut offset = 0i32;
        if !u {
            offset -= regs_size;
        }

        let post_offset = if w {
            if u { regs_size } else { -regs_size }
        } else {
            0
        };

        let regs = if double_width {
            register_range / 2
        } else {
            register_range
        };
        if register_range == 0 || register_range > 32 || vd + regs > 32 {
            return OpCode32Simd::Undefined(undefined_base(address, op_code, is_thumb));
        }

        OpCode32Simd::SimdMemMult(Self {
            base: b,
            rn,
            vd,
            register_range,
            offset,
            post_offset,
            is_load,
            double_width,
            add: u,
        })
    }
}

// ---------------------------------------------------------------------------
// SimdMemPair
// ---------------------------------------------------------------------------

/// SIMD pair memory data.
#[derive(Debug, Clone, Copy)]
pub struct OpCode32SimdMemPairData {
    pub base: OpCode32Base,
    pub vd: u32,
    pub rn: u32,
    pub rm: u32,
    pub align: u32,
    pub w_back: bool,
    pub register_index: bool,
    pub size: u32,
    pub regs: u32,
    pub increment: u32,
}

/// Regs map for pair instructions: 4 entries per nibble pattern.
const PAIR_REGS_MAP: [u32; 16] = [1, 1, 4, 2, 1, 1, 3, 1, 1, 1, 2, 1, 1, 1, 1, 1];

impl OpCode32SimdMemPairData {
    /// Create as `OpCode32Simd::SimdMemPair`.
    #[must_use]
    pub const fn create(
        inst_name: InstName,
        address: u64,
        op_code: u32,
        is_thumb: bool,
    ) -> OpCode32Simd {
        let b = base32(inst_name, address, op_code, is_thumb);
        let vd = ((op_code >> 18) & 0x10) | ((op_code >> 12) & 0xF);
        let size = (op_code >> 6) & 3;
        let align = (op_code >> 4) & 3;
        let rm = op_code & 0xF;
        let rn = (op_code >> 16) & 0xF;
        let w_back = rm != PC_REG;
        let register_index = rm != PC_REG && rm != SP_REG;
        let regs = PAIR_REGS_MAP[((op_code >> 8) & 0xF) as usize];
        let increment = ((op_code >> 8) & 1) + 1;

        OpCode32Simd::SimdMemPair(Self {
            base: b,
            vd,
            rn,
            rm,
            align,
            w_back,
            register_index,
            size,
            regs,
            increment,
        })
    }
}

// ---------------------------------------------------------------------------
// SimdMemImm
// ---------------------------------------------------------------------------

/// SIMD memory with immediate data.
#[derive(Debug, Clone, Copy)]
pub struct OpCode32SimdMemImmData {
    pub base: OpCode32Base,
    pub vd: u32,
    pub rn: u32,
    pub size: u32,
    pub add: bool,
    pub immediate: i32,
}

impl OpCode32SimdMemImmData {
    /// Create as `OpCode32Simd::SimdMemImm`.
    #[must_use]
    pub const fn create(
        inst_name: InstName,
        address: u64,
        op_code: u32,
        is_thumb: bool,
    ) -> OpCode32Simd {
        let b = base32(inst_name, address, op_code, is_thumb);
        let size = (op_code >> 8) & 3;
        let mut immediate = (op_code & 0xFF) as i32;
        immediate <<= if size == 1 { 1 } else { 2 };
        let add = (op_code & (1 << 23)) != 0;
        let rn = (op_code >> 16) & 0xF;

        let single = size != 3;
        let vd = if single {
            ((op_code >> 22) & 1) | ((op_code >> 11) & 0x1E)
        } else {
            ((op_code >> 18) & 0x10) | ((op_code >> 12) & 0xF)
        };

        OpCode32Simd::SimdMemImm(Self {
            base: b,
            vd,
            rn,
            size,
            add,
            immediate,
        })
    }
}

// ---------------------------------------------------------------------------
// SimdTbl
// ---------------------------------------------------------------------------

/// Table lookup data.
#[derive(Debug, Clone, Copy)]
pub struct OpCode32SimdTblData {
    pub simd_reg: OpCode32SimdRegData,
    pub length: u32,
}

impl OpCode32SimdTblData {
    /// Create as `OpCode32Simd::SimdTbl`.
    #[must_use]
    pub fn create(inst_name: InstName, address: u64, op_code: u32, is_thumb: bool) -> OpCode32Simd {
        let mut data = OpCode32SimdRegData::decode(inst_name, address, op_code, is_thumb);
        let length = (op_code >> 8) & 3;
        data.simd.size = 0;
        let tbl_opc = u32::from(data.simd.q);
        data.simd.opc = tbl_opc;
        data.simd.q = false;
        data.simd.register_size = RegisterSize::Simd64;

        if data.vn + length + 1 > 32 {
            return OpCode32Simd::Undefined(undefined_base(address, op_code, is_thumb));
        }
        OpCode32Simd::SimdTbl(Self {
            simd_reg: data,
            length,
        })
    }
}

// ---------------------------------------------------------------------------
// SimdSpecial
// ---------------------------------------------------------------------------

/// Special register transfer data (VMRS/VMSR).
#[derive(Debug, Clone, Copy)]
pub struct OpCode32SimdSpecialData {
    pub base: OpCode32Base,
    pub rt: u32,
    pub sreg: u32,
}

impl OpCode32SimdSpecialData {
    /// Create as `OpCode32Simd::SimdSpecial`.
    #[must_use]
    pub const fn create(
        inst_name: InstName,
        address: u64,
        op_code: u32,
        is_thumb: bool,
    ) -> OpCode32Simd {
        let b = base32(inst_name, address, op_code, is_thumb);
        OpCode32Simd::SimdSpecial(Self {
            base: b,
            rt: (op_code >> 12) & 0xF,
            sreg: (op_code >> 16) & 0xF,
        })
    }
}

// ---------------------------------------------------------------------------
// SimdS (scalar VFP)
// ---------------------------------------------------------------------------

/// Scalar VFP operation data.
#[derive(Debug, Clone, Copy)]
pub struct OpCode32SimdSData {
    pub base: OpCode32Base,
    pub vd: u32,
    pub vm: u32,
    pub opc: u32,
    pub opc2: u32,
    pub size: u32,
    pub register_size: RegisterSize,
}

impl OpCode32SimdSData {
    const fn decode(inst_name: InstName, address: u64, op_code: u32, is_thumb: bool) -> Self {
        let b = base32(inst_name, address, op_code, is_thumb);
        let size = (op_code >> 8) & 3;
        let single = size != 3;
        let register_size = if single {
            RegisterSize::Int32
        } else {
            RegisterSize::Int64
        };

        let (vm, vd) = if single {
            (
                ((op_code >> 5) & 1) | ((op_code << 1) & 0x1E),
                ((op_code >> 22) & 1) | ((op_code >> 11) & 0x1E),
            )
        } else {
            (
                ((op_code >> 1) & 0x10) | (op_code & 0xF),
                ((op_code >> 18) & 0x10) | ((op_code >> 12) & 0xF),
            )
        };

        Self {
            base: b,
            vd,
            vm,
            opc: (op_code >> 15) & 3,
            opc2: (op_code >> 16) & 7,
            size,
            register_size,
        }
    }

    /// Create as `OpCode32Simd::SimdS`.
    #[must_use]
    pub const fn create(
        inst_name: InstName,
        address: u64,
        op_code: u32,
        is_thumb: bool,
    ) -> OpCode32Simd {
        OpCode32Simd::SimdS(Self::decode(inst_name, address, op_code, is_thumb))
    }
}

// ---------------------------------------------------------------------------
// SimdRegS (scalar VFP with Vn)
// ---------------------------------------------------------------------------

/// Scalar VFP with Vn register data.
#[derive(Debug, Clone, Copy)]
pub struct OpCode32SimdRegSData {
    pub simd_s: OpCode32SimdSData,
    pub vn: u32,
}

impl OpCode32SimdRegSData {
    const fn decode(inst_name: InstName, address: u64, op_code: u32, is_thumb: bool) -> Self {
        let simd_s = OpCode32SimdSData::decode(inst_name, address, op_code, is_thumb);
        let single = simd_s.size != 3;
        let vn = if single {
            ((op_code >> 7) & 1) | ((op_code >> 15) & 0x1E)
        } else {
            ((op_code >> 3) & 0x10) | ((op_code >> 16) & 0xF)
        };
        Self { simd_s, vn }
    }

    /// Create as `OpCode32Simd::SimdRegS`.
    #[must_use]
    pub const fn create(
        inst_name: InstName,
        address: u64,
        op_code: u32,
        is_thumb: bool,
    ) -> OpCode32Simd {
        OpCode32Simd::SimdRegS(Self::decode(inst_name, address, op_code, is_thumb))
    }
}

// ---------------------------------------------------------------------------
// SimdSel
// ---------------------------------------------------------------------------

/// SIMD select mode.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum SimdSelMode {
    /// Equal.
    Eq = 0,
    /// Overflow set.
    Vs = 1,
    /// Greater or equal.
    Ge = 2,
    /// Greater than.
    Gt = 3,
}

/// SIMD select data.
#[derive(Debug, Clone, Copy)]
pub struct OpCode32SimdSelData {
    pub simd_reg_s: OpCode32SimdRegSData,
    pub cc: SimdSelMode,
}

impl OpCode32SimdSelData {
    /// Create as `OpCode32Simd::SimdSel`.
    #[must_use]
    pub const fn create(
        inst_name: InstName,
        address: u64,
        op_code: u32,
        is_thumb: bool,
    ) -> OpCode32Simd {
        let data = OpCode32SimdRegSData::decode(inst_name, address, op_code, is_thumb);
        let cc = match (op_code >> 20) & 3 {
            0 => SimdSelMode::Eq,
            1 => SimdSelMode::Vs,
            2 => SimdSelMode::Ge,
            _ => SimdSelMode::Gt,
        };
        OpCode32Simd::SimdSel(Self {
            simd_reg_s: data,
            cc,
        })
    }
}

// ---------------------------------------------------------------------------
// SimdCvtFI
// ---------------------------------------------------------------------------

/// Scalar convert float/int data.
#[derive(Debug, Clone, Copy)]
pub struct OpCode32SimdCvtFIData {
    pub simd_s: OpCode32SimdSData,
}

impl OpCode32SimdCvtFIData {
    /// Create as `OpCode32Simd::SimdCvtFI`.
    #[must_use]
    pub const fn create(
        inst_name: InstName,
        address: u64,
        op_code: u32,
        is_thumb: bool,
    ) -> OpCode32Simd {
        let mut data = OpCode32SimdSData::decode(inst_name, address, op_code, is_thumb);
        data.opc = (op_code >> 7) & 1;

        let opc2 = data.opc2;
        let to_integer = (opc2 & 0b100) != 0;

        if to_integer {
            data.vd = ((op_code >> 22) & 1) | ((op_code >> 11) & 0x1E);
        } else {
            data.vm = ((op_code >> 5) & 1) | ((op_code << 1) & 0x1E);
        }

        OpCode32Simd::SimdCvtFI(Self { simd_s: data })
    }
}

// ---------------------------------------------------------------------------
// SimdCvtTB
// ---------------------------------------------------------------------------

/// Half-precision convert top/bottom data.
#[derive(Debug, Clone, Copy)]
pub struct OpCode32SimdCvtTBData {
    pub base: OpCode32Base,
    pub vd: u32,
    pub vm: u32,
    pub op: bool,
    pub t: bool,
    pub size: u32,
    pub register_size: RegisterSize,
}

impl OpCode32SimdCvtTBData {
    /// Create as `OpCode32Simd::SimdCvtTB`.
    #[must_use]
    pub const fn create(
        inst_name: InstName,
        address: u64,
        op_code: u32,
        is_thumb: bool,
    ) -> OpCode32Simd {
        let b = base32(inst_name, address, op_code, is_thumb);
        let op = ((op_code >> 16) & 1) != 0;
        let t = ((op_code >> 7) & 1) != 0;
        let size = (op_code >> 8) & 1;
        let register_size = if size == 1 {
            RegisterSize::Int64
        } else {
            RegisterSize::Int32
        };

        let (vm, vd) = if size == 1 {
            if op {
                (
                    ((op_code >> 1) & 0x10) | (op_code & 0xF),
                    ((op_code >> 22) & 1) | ((op_code >> 11) & 0x1E),
                )
            } else {
                (
                    ((op_code >> 5) & 1) | ((op_code << 1) & 0x1E),
                    ((op_code >> 18) & 0x10) | ((op_code >> 12) & 0xF),
                )
            }
        } else {
            (
                ((op_code >> 5) & 1) | ((op_code << 1) & 0x1E),
                ((op_code >> 22) & 1) | ((op_code >> 11) & 0x1E),
            )
        };

        OpCode32Simd::SimdCvtTB(Self {
            base: b,
            vd,
            vm,
            op,
            t,
            size,
            register_size,
        })
    }
}

// ---------------------------------------------------------------------------
// SimdCvtFFixed
// ---------------------------------------------------------------------------

/// Convert float/fixed data.
#[derive(Debug, Clone, Copy)]
pub struct OpCode32SimdCvtFFixedData {
    pub simd: OpCode32SimdData,
    pub fbits: u32,
}

impl OpCode32SimdCvtFFixedData {
    /// Create as `OpCode32Simd::SimdCvtFFixed`.
    #[must_use]
    pub fn create(inst_name: InstName, address: u64, op_code: u32, is_thumb: bool) -> OpCode32Simd {
        let mut simd = OpCode32SimdData::decode(inst_name, address, op_code, is_thumb);
        simd.opc = (op_code >> 8) & 1;
        simd.size = if simd.opc == 1 { 0 } else { 2 };
        let fbits = 64 - ((op_code >> 16) & 0x3F);

        if vector_arguments_invalid(simd.q, &[simd.vd as i32, simd.vm as i32]) {
            return OpCode32Simd::Undefined(undefined_base(address, op_code, is_thumb));
        }
        OpCode32Simd::SimdCvtFFixed(Self { simd, fbits })
    }
}

// ---------------------------------------------------------------------------
// SimdImm
// ---------------------------------------------------------------------------

/// SIMD modified immediate data.
#[derive(Debug, Clone, Copy)]
pub struct OpCode32SimdImmData {
    pub base: OpCode32Base,
    pub vd: u32,
    pub q: bool,
    pub immediate: i64,
    pub size: u32,
    pub register_size: RegisterSize,
}

impl OpCode32SimdImmData {
    /// Create as `OpCode32Simd::SimdImm`.
    #[must_use]
    pub fn create(inst_name: InstName, address: u64, op_code: u32, is_thumb: bool) -> OpCode32Simd {
        let b = base32(inst_name, address, op_code, is_thumb);
        let vd = ((op_code >> 18) & 0x10) | ((op_code >> 12) & 0xF);
        let q = ((op_code >> 6) & 1) != 0;

        let c_mode = (op_code >> 8) & 0xF;
        let op = (op_code >> 5) & 1;

        let mut imm = i64::from(op_code & 0xF);
        imm |= i64::from((op_code >> 12) & 0x70);
        imm |= i64::from((op_code >> (if is_thumb { 21 } else { 17 })) & 0x80);

        let (immediate, size) = get_simd_immediate_and_size(c_mode, op, imm);
        let register_size = if q {
            RegisterSize::Simd128
        } else {
            RegisterSize::Simd64
        };

        if vector_arguments_invalid(q, &[vd as i32]) {
            return OpCode32Simd::Undefined(undefined_base(address, op_code, is_thumb));
        }

        OpCode32Simd::SimdImm(Self {
            base: b,
            vd,
            q,
            immediate,
            size,
            register_size,
        })
    }
}

// ---------------------------------------------------------------------------
// SimdImm44
// ---------------------------------------------------------------------------

/// SIMD 4+4 bit float immediate data (VFP const).
#[derive(Debug, Clone, Copy)]
pub struct OpCode32SimdImm44Data {
    pub base: OpCode32Base,
    pub vd: u32,
    pub immediate: i64,
    pub size: u32,
    pub register_size: RegisterSize,
}

impl OpCode32SimdImm44Data {
    /// Create as `OpCode32Simd::SimdImm44`.
    #[must_use]
    pub fn create(inst_name: InstName, address: u64, op_code: u32, is_thumb: bool) -> OpCode32Simd {
        let b = base32(inst_name, address, op_code, is_thumb);
        let size = (op_code >> 8) & 3;
        let single = size != 3;
        let vd = if single {
            ((op_code >> 22) & 1) | ((op_code >> 11) & 0x1E)
        } else {
            ((op_code >> 18) & 0x10) | ((op_code >> 12) & 0xF)
        };

        let imm = (op_code & 0xF) | ((op_code >> 12) & 0xF0);
        let helper = DecoderHelper::new();
        let immediate = if size == 3 {
            helper.imm8_to_fp64(imm as u8) as i64
        } else {
            i64::from(helper.imm8_to_fp32(imm as u8) as i32)
        };

        let register_size = if single {
            RegisterSize::Int32
        } else {
            RegisterSize::Int64
        };

        OpCode32Simd::SimdImm44(Self {
            base: b,
            vd,
            immediate,
            size,
            register_size,
        })
    }
}

// ---------------------------------------------------------------------------
// SimdLong
// ---------------------------------------------------------------------------

/// SIMD long with U flag data.
#[derive(Debug, Clone, Copy)]
pub struct OpCode32SimdLongData {
    pub base: OpCode32Base,
    pub vd: u32,
    pub vm: u32,
    pub size: u32,
    pub u_flag: bool,
    pub register_size: RegisterSize,
}

impl OpCode32SimdLongData {
    /// Create as `OpCode32Simd::SimdLong`.
    #[must_use]
    pub const fn create(
        inst_name: InstName,
        address: u64,
        op_code: u32,
        is_thumb: bool,
    ) -> OpCode32Simd {
        let b = base32(inst_name, address, op_code, is_thumb);
        let imm3h = (op_code >> 19) & 7;
        let size = match imm3h {
            1 => 0,
            2 => 1,
            4 => 2,
            _ => {
                return OpCode32Simd::SimdLong(Self {
                    base: b,
                    vd: 0,
                    vm: 0,
                    size: 0,
                    u_flag: false,
                    register_size: RegisterSize::Simd64,
                });
            }
        };

        let u_flag = ((op_code >> (if is_thumb { 28 } else { 24 })) & 1) != 0;
        let vd = ((op_code >> 18) & 0x10) | ((op_code >> 12) & 0xF);
        let vm = ((op_code >> 1) & 0x10) | (op_code & 0xF);

        OpCode32Simd::SimdLong(Self {
            base: b,
            vd,
            vm,
            size,
            u_flag,
            register_size: RegisterSize::Simd64,
        })
    }
}

// ---------------------------------------------------------------------------
// SimdRev
// ---------------------------------------------------------------------------

/// SIMD reverse data.
#[derive(Debug, Clone, Copy)]
pub struct OpCode32SimdRevData {
    pub base: OpCode32Base,
    pub vd: u32,
    pub vm: u32,
    pub size: u32,
    pub opc: u32,
    pub q: bool,
    pub register_size: RegisterSize,
}

impl OpCode32SimdRevData {
    /// Create as `OpCode32Simd::SimdRev`.
    #[must_use]
    pub fn create(inst_name: InstName, address: u64, op_code: u32, is_thumb: bool) -> OpCode32Simd {
        // Inherits CmpZ decode (size from [19:18])
        let mut simd = OpCode32SimdData::decode(inst_name, address, op_code, is_thumb);
        simd.size = (op_code >> 18) & 3;

        if simd.opc + simd.size >= 3 {
            return OpCode32Simd::Undefined(undefined_base(address, op_code, is_thumb));
        }

        if vector_arguments_invalid(simd.q, &[simd.vd as i32, simd.vm as i32]) {
            return OpCode32Simd::Undefined(undefined_base(address, op_code, is_thumb));
        }

        // Swap size/opc: true size = 3 - Opc, true opc = original size
        let temp_size = simd.size;
        let new_size = 3 - simd.opc;
        let new_opc = temp_size;

        OpCode32Simd::SimdRev(Self {
            base: simd.base,
            vd: simd.vd,
            vm: simd.vm,
            size: new_size,
            opc: new_opc,
            q: simd.q,
            register_size: simd.register_size,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn vmov_imm_cmode15_op0_decodes_fp32_not_i64() {
        // VMOV.F32 Q0, #1.0 -> cmode=1111 (15), op=0, imm8=0x70 (a=0, b=1, cdefgh=0x30)
        // Expected IEEE-754 float bits: 0x3F80_0000 (1.0f), size=2 (32-bit).
        let (imm, size) = get_simd_immediate_and_size(0x70, 15, 0);
        assert_eq!(size, 2);
        assert_eq!(imm as u32, 1.0_f32.to_bits());

        // VMOV.F32 Q0, #-1.0 -> cmode=1111 (15), op=0, imm8=0xF0 (a=1, b=1, cdefgh=0x30)
        // Expected IEEE-754 float bits: 0xBF80_0000 (-1.0f), size=2 (32-bit).
        let (imm_neg, size_neg) = get_simd_immediate_and_size(0xF0, 15, 0);
        assert_eq!(size_neg, 2);
        assert_eq!(imm_neg as u32, (-1.0_f32).to_bits());

        // VMOV.I64 Q0, #0xFF00_0000_0000_00FF -> cmode=1110 (14), op=1, imm8=0x81.
        let (imm64, size64) = get_simd_immediate_and_size(0x81, 14, 1);
        assert_eq!(size64, 3);
        assert_eq!(imm64 as u64, 0xFF00_0000_0000_00FF);

        // VMOV.I8 Q0, #0x5A -> cmode=1110 (14), op=0, imm8=0x5A.
        let (imm8, size8) = get_simd_immediate_and_size(0x5A, 14, 0);
        assert_eq!(size8, 0);
        assert_eq!(imm8, 0x5A);
    }

    #[test]
    fn vrecpe_u32_decodes_32bit_size() {
        // VRECPE.U32 D0, D1: F=0 (bit 8 = 0), size=10 (bits [19:18] = 2).
        let op = OpCode32SimdData::create_sqrte(InstName::Vrecpe, 0x1000, 0xF3BB_0401, false);
        let OpCode32Simd::SimdSqrte(data) = op else {
            panic!("expected SimdSqrte variant");
        };
        assert!(!data.f);
        assert_eq!(data.size, 2);
    }
}
