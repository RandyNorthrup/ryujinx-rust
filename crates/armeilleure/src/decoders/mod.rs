// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! ARM64/ARM32 instruction decoders.
//!
//! This module provides instruction decoding for `AArch64`, `AArch32` (ARM),
//! and Thumb instruction sets. Each raw instruction word is decoded into
//! a typed [`OpCode`] variant that exposes the relevant operand fields
//! (registers, immediates, shifts, etc.).
//!
//! The decoder uses a fast 4096-bucket lookup table indexed by specific
//! bits of the instruction word, with mask/value matching within each bucket.

mod bit_utils;
mod condition;
mod data_op;
mod decoder;
mod decoder_helper;
mod decoder_mode;
mod inst_name;
mod int_type;
mod jump_table;
mod opcode;
mod opcode32;
mod opcode32_simd;
mod opcode_t16;
mod opcode_t32;
mod opcode_table;
mod opcode_table_arm32;
mod register_size;
mod shift_type;

pub use bit_utils::{fill_with_ones, highest_bit_set, replicate, rotate_right};
pub use condition::Condition;
pub use data_op::DataOp;
pub use decoder::{
    Arm32Block, Block, INSTRUCTION_SIZE, decode_a32_function, decode_a32_single_block,
    decode_function, decode_function_across_calls, decode_single_block, direct_branch_target,
    is_block_terminator,
};
pub use decoder_helper::{
    BitMask, DecoderHelper, decode_bit_mask, decode_imm_s14_2, decode_imm_s19_2, decode_imm24_2,
    decode_imm26_2, vector_arguments_invalid,
};
pub use decoder_mode::DecoderMode;
pub use inst_name::InstName;
pub use int_type::IntType;
pub use jump_table::{JumpTable, find_jump_table};
pub use opcode::{
    OpCode, OpCodeAdr, OpCodeAlu, OpCodeAluBinary, OpCodeAluImm, OpCodeAluRs, OpCodeAluRx,
    OpCodeBImm, OpCodeBImmAl, OpCodeBImmCmp, OpCodeBImmCond, OpCodeBImmTest, OpCodeBReg, OpCodeBfm,
    OpCodeCcmp, OpCodeCcmpImm, OpCodeCcmpReg, OpCodeCsel, OpCodeException, OpCodeMem, OpCodeMemEx,
    OpCodeMemImm, OpCodeMemLit, OpCodeMemPair, OpCodeMemReg, OpCodeMov, OpCodeMul, OpCodeSimd,
    OpCodeSimdCvt, OpCodeSimdExt, OpCodeSimdFcond, OpCodeSimdFmov, OpCodeSimdImm, OpCodeSimdIns,
    OpCodeSimdMemImm, OpCodeSimdMemLit, OpCodeSimdMemMs, OpCodeSimdMemPair, OpCodeSimdMemReg,
    OpCodeSimdMemSs, OpCodeSimdReg, OpCodeSimdRegElem, OpCodeSimdRegElemF, OpCodeSimdShImm,
    OpCodeSimdTbl, OpCodeSystem,
};
pub use opcode_t16::{
    MakeOpT16, OpCodeT16, OpCodeT16AddSubImm3, OpCodeT16AddSubReg, OpCodeT16AddSubSp, OpCodeT16Adr,
    OpCodeT16AluImm8, OpCodeT16AluImmZero, OpCodeT16AluRegHigh, OpCodeT16AluRegLow, OpCodeT16AluUx,
    OpCodeT16BImm8, OpCodeT16BImm11, OpCodeT16BImmCmp, OpCodeT16BReg, OpCodeT16Exception,
    OpCodeT16IfThen, OpCodeT16MemImm5, OpCodeT16MemLit, OpCodeT16MemMult, OpCodeT16MemReg,
    OpCodeT16MemSp, OpCodeT16MemStack, OpCodeT16ShiftImm, OpCodeT16ShiftReg, OpCodeT16SpRel,
};
pub use opcode_t32::{
    MakeOpT32, OpCodeT32, OpCodeT32Alu, OpCodeT32AluBf, OpCodeT32AluImm, OpCodeT32AluImm12,
    OpCodeT32AluMla, OpCodeT32AluReg, OpCodeT32AluRsImm, OpCodeT32AluUmull, OpCodeT32AluUx,
    OpCodeT32BImm20, OpCodeT32BImm24, OpCodeT32MemImm8, OpCodeT32MemImm8D, OpCodeT32MemImm12,
    OpCodeT32MemLdEx, OpCodeT32MemMult, OpCodeT32MemRsImm, OpCodeT32MemStEx, OpCodeT32MovImm16,
    OpCodeT32ShiftReg, OpCodeT32Tb,
};
pub use opcode_table::OpCodeTable;
pub use opcode_table_arm32::{AArch32Inst, Arm32Emitter, OpCodeTableArm32};
pub use opcode32::{
    MakeOp32, OpCode32, OpCode32Alu, OpCode32AluBf, OpCode32AluImm, OpCode32AluImm16,
    OpCode32AluMla, OpCode32AluReg, OpCode32AluRsImm, OpCode32AluRsReg, OpCode32AluUmull,
    OpCode32AluUx, OpCode32BImm, OpCode32BReg, OpCode32Base, OpCode32Exception, OpCode32Mem,
    OpCode32MemImm, OpCode32MemImm8, OpCode32MemLdEx, OpCode32MemMult, OpCode32MemReg,
    OpCode32MemRsImm, OpCode32MemStEx, OpCode32Mrs, OpCode32MsrReg, OpCode32Sat, OpCode32Sat16,
    OpCode32System,
};
pub use opcode32_simd::{
    MakeOpSimd32, OpCode32Simd, OpCode32SimdCvtFFixedData, OpCode32SimdCvtFIData,
    OpCode32SimdCvtTBData, OpCode32SimdData, OpCode32SimdDupElemData, OpCode32SimdDupGpData,
    OpCode32SimdExtData, OpCode32SimdImm44Data, OpCode32SimdImmData, OpCode32SimdLongData,
    OpCode32SimdMemImmData, OpCode32SimdMemMultData, OpCode32SimdMemPairData,
    OpCode32SimdMemSingleData, OpCode32SimdMovGpData, OpCode32SimdMovGpDoubleData,
    OpCode32SimdMovGpElemData, OpCode32SimdRegData, OpCode32SimdRegElemData,
    OpCode32SimdRegLongData, OpCode32SimdRegSData, OpCode32SimdRevData, OpCode32SimdSData,
    OpCode32SimdSelData, OpCode32SimdShImmData, OpCode32SimdSpecialData, OpCode32SimdTblData,
    SimdSelMode,
};
pub use register_size::RegisterSize;
pub use shift_type::ShiftType;
