// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! Exclusive / ordered memory instruction emitters (A32).
//!
//! Mirrors the C# `InstEmit32` partial class for CLREX, CSDB, DMB, DSB,
//! LDREX, LDREXB, LDREXD, LDREXH, LDA, LDAB, LDAEX, LDAEXB, LDAEXD,
//! LDAEXH, LDAH, STREX, STREXB, STREXD, STREXH, STL, STLB, STLEX,
//! STLEXB, STLEXD, STLEXH, STLH.

#![allow(
    dead_code,
    clippy::cast_possible_wrap,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss
)]

use crate::decoders::OpCode32;
use crate::intermediate_repr::{BasicBlockFrequency, OperandType};
use crate::state::PState;
use crate::translation::ArmEmitterContext;

use super::inst_emit_helper::{get_flag, get_int_a32, set_int_a32};
use super::inst_emit_memory_ex_helper::{
    emit_clear_exclusive, emit_compiler_barrier, emit_load_exclusive, emit_store_exclusive,
};

// =========================================================================
// Size constants
// =========================================================================

const BYTE_SIZE_LOG2: i32 = 0;
const HWORD_SIZE_LOG2: i32 = 1;
const WORD_SIZE_LOG2: i32 = 2;
const DWORD_SIZE_LOG2: i32 = 3;

// =========================================================================
// Access type flags
// =========================================================================

#[derive(Clone, Copy)]
struct AccessType(u32);

impl AccessType {
    const LOAD: u32 = 2;
    const SIGNED: u32 = 1;
    const ORDERED: u32 = 4;
    const EXCLUSIVE: u32 = 8;

    const LOAD_ZX_EX: Self = Self(Self::LOAD | Self::EXCLUSIVE);
    const LOAD_ZX_ORD: Self = Self(Self::LOAD | Self::ORDERED);
    const LOAD_ZX_ORD_EX: Self = Self(Self::LOAD | Self::ORDERED | Self::EXCLUSIVE);
    const STORE_EX: Self = Self(Self::EXCLUSIVE);
    const STORE_ORD: Self = Self(Self::ORDERED);
    const STORE_ORD_EX: Self = Self(Self::ORDERED | Self::EXCLUSIVE);

    const fn is_load(self) -> bool {
        self.0 & Self::LOAD != 0
    }
    const fn is_ordered(self) -> bool {
        self.0 & Self::ORDERED != 0
    }
    const fn is_exclusive(self) -> bool {
        self.0 & Self::EXCLUSIVE != 0
    }
}

// =========================================================================
// Public entry points
// =========================================================================

pub fn emit_clrex_32(ctx: &mut ArmEmitterContext) {
    emit_clear_exclusive(ctx);
}

pub const fn emit_csdb_32(_ctx: &mut ArmEmitterContext) {
    // No-op.
}

pub fn emit_dmb_32(ctx: &mut ArmEmitterContext) {
    // The option field is in the same place in the A32 and T32 encodings, and its
    // low bits mean the same as `CRm<1:0>` of the A64 `DMB`: `01` is `*LD`, `10` is
    // `*ST`. Neither orders Store-Load, the one pair x86-64 TSO does not.
    let option = ctx.curr_op.expect("no current opcode").raw_op_code() & 0xF;
    let load_or_store_only = matches!(option & 0b11, 0b01 | 0b10);
    if cfg!(target_arch = "x86_64") && load_or_store_only {
        emit_compiler_barrier(ctx);
    } else {
        emit_barrier(ctx);
    }
}

pub fn emit_dsb_32(ctx: &mut ArmEmitterContext) {
    emit_barrier(ctx);
}

// Exclusive loads.
pub fn emit_ldrex(ctx: &mut ArmEmitterContext) {
    emit_ex_load(ctx, WORD_SIZE_LOG2, AccessType::LOAD_ZX_EX);
}

pub fn emit_ldrexb(ctx: &mut ArmEmitterContext) {
    emit_ex_load(ctx, BYTE_SIZE_LOG2, AccessType::LOAD_ZX_EX);
}

pub fn emit_ldrexd(ctx: &mut ArmEmitterContext) {
    emit_ex_load(ctx, DWORD_SIZE_LOG2, AccessType::LOAD_ZX_EX);
}

pub fn emit_ldrexh(ctx: &mut ArmEmitterContext) {
    emit_ex_load(ctx, HWORD_SIZE_LOG2, AccessType::LOAD_ZX_EX);
}

// Acquire loads.
pub fn emit_lda(ctx: &mut ArmEmitterContext) {
    emit_ex_load(ctx, WORD_SIZE_LOG2, AccessType::LOAD_ZX_ORD);
}

pub fn emit_ldab(ctx: &mut ArmEmitterContext) {
    emit_ex_load(ctx, BYTE_SIZE_LOG2, AccessType::LOAD_ZX_ORD);
}

pub fn emit_ldaex(ctx: &mut ArmEmitterContext) {
    emit_ex_load(ctx, WORD_SIZE_LOG2, AccessType::LOAD_ZX_ORD_EX);
}

pub fn emit_ldaexb(ctx: &mut ArmEmitterContext) {
    emit_ex_load(ctx, BYTE_SIZE_LOG2, AccessType::LOAD_ZX_ORD_EX);
}

pub fn emit_ldaexd(ctx: &mut ArmEmitterContext) {
    emit_ex_load(ctx, DWORD_SIZE_LOG2, AccessType::LOAD_ZX_ORD_EX);
}

pub fn emit_ldaexh(ctx: &mut ArmEmitterContext) {
    emit_ex_load(ctx, HWORD_SIZE_LOG2, AccessType::LOAD_ZX_ORD_EX);
}

pub fn emit_ldah(ctx: &mut ArmEmitterContext) {
    emit_ex_load(ctx, HWORD_SIZE_LOG2, AccessType::LOAD_ZX_ORD);
}

// Exclusive stores.
pub fn emit_strex(ctx: &mut ArmEmitterContext) {
    emit_ex_store(ctx, WORD_SIZE_LOG2, AccessType::STORE_EX);
}

pub fn emit_strexb(ctx: &mut ArmEmitterContext) {
    emit_ex_store(ctx, BYTE_SIZE_LOG2, AccessType::STORE_EX);
}

pub fn emit_strexd(ctx: &mut ArmEmitterContext) {
    emit_ex_store(ctx, DWORD_SIZE_LOG2, AccessType::STORE_EX);
}

pub fn emit_strexh(ctx: &mut ArmEmitterContext) {
    emit_ex_store(ctx, HWORD_SIZE_LOG2, AccessType::STORE_EX);
}

// Release stores.
pub fn emit_stl(ctx: &mut ArmEmitterContext) {
    emit_ex_store(ctx, WORD_SIZE_LOG2, AccessType::STORE_ORD);
}

pub fn emit_stlb(ctx: &mut ArmEmitterContext) {
    emit_ex_store(ctx, BYTE_SIZE_LOG2, AccessType::STORE_ORD);
}

pub fn emit_stlex(ctx: &mut ArmEmitterContext) {
    emit_ex_store(ctx, WORD_SIZE_LOG2, AccessType::STORE_ORD_EX);
}

pub fn emit_stlexb(ctx: &mut ArmEmitterContext) {
    emit_ex_store(ctx, BYTE_SIZE_LOG2, AccessType::STORE_ORD_EX);
}

pub fn emit_stlexd(ctx: &mut ArmEmitterContext) {
    emit_ex_store(ctx, DWORD_SIZE_LOG2, AccessType::STORE_ORD_EX);
}

pub fn emit_stlexh(ctx: &mut ArmEmitterContext) {
    emit_ex_store(ctx, HWORD_SIZE_LOG2, AccessType::STORE_ORD_EX);
}

pub fn emit_stlh(ctx: &mut ArmEmitterContext) {
    emit_ex_store(ctx, HWORD_SIZE_LOG2, AccessType::STORE_ORD);
}

// =========================================================================
// Private helpers
// =========================================================================

fn emit_ex_load(ctx: &mut ArmEmitterContext, size: i32, acc_type: AccessType) {
    let curr = ctx.curr_op.expect("no current opcode");
    let (rn, rt, rt2, immediate) = match curr {
        crate::translation::CurrOp::A32(OpCode32::MemLdEx(v)) => {
            (v.mem.rn, v.mem.rt, v.mem.rt | 1, 0)
        }
        crate::translation::CurrOp::T32(crate::decoders::OpCodeT32::MemLdEx(v)) => {
            (v.rn, v.rt, v.rt2, v.immediate)
        }
        _ => panic!("emit_ex_load: expected A32 or T32 MemLdEx opcode"),
    };

    let base_addr = get_int_a32(ctx, rn as i32);
    let address = if immediate != 0 {
        let off = ctx.ctx.const_i32(immediate);
        ctx.ctx.add(base_addr, off)
    } else {
        ctx.ctx.copy(base_addr)
    };

    let value = emit_load_exclusive(ctx, address, acc_type.is_exclusive(), size);
    if size == DWORD_SIZE_LOG2 {
        let value_low = ctx.ctx.convert_i64_to_i32(value);
        let value_low = ctx.ctx.zero_extend32(OperandType::I64, value_low);
        let shift = ctx.ctx.const_i32(32);
        let value_high = ctx.ctx.shift_right_ui(value, shift);

        // Endianness branching.
        let lbl_big_endian = ctx.ctx.label();
        let lbl_end = ctx.ctx.label();

        let e_flag = get_flag(ctx, PState::EFlag);
        ctx.ctx
            .branch_if_true(lbl_big_endian, e_flag, BasicBlockFrequency::Cold);

        // Little-endian.
        set_int_a32(ctx, rt as i32, value_low);
        set_int_a32(ctx, rt2 as i32, value_high);

        ctx.ctx.branch(lbl_end);

        ctx.ctx
            .mark_label(lbl_big_endian, BasicBlockFrequency::Cold);

        // Big-endian (swapped).
        set_int_a32(ctx, rt2 as i32, value_low);
        set_int_a32(ctx, rt as i32, value_high);

        ctx.ctx.mark_label(lbl_end, BasicBlockFrequency::Default);
    } else {
        set_int_a32(ctx, rt as i32, value);
    }

    // x86-64 loads have Acquire semantics in hardware, and `STL*` ends with a full
    // barrier, so only Cranelift must be kept from moving accesses across this load.
    if acc_type.is_ordered() {
        if cfg!(target_arch = "x86_64") {
            emit_compiler_barrier(ctx);
        } else {
            emit_barrier(ctx);
        }
    }
}

fn emit_ex_store(ctx: &mut ArmEmitterContext, size: i32, acc_type: AccessType) {
    let curr = ctx.curr_op.expect("no current opcode");
    let (rn, rt, rt2, rd, immediate) = match curr {
        crate::translation::CurrOp::A32(OpCode32::MemStEx(v)) => {
            (v.mem.rn, v.mem.rt, v.mem.rt | 1, v.rd, 0)
        }
        crate::translation::CurrOp::T32(crate::decoders::OpCodeT32::MemStEx(v)) => {
            (v.rn, v.rt, v.rt2, v.rd, v.immediate)
        }
        _ => panic!("emit_ex_store: expected A32 or T32 MemStEx opcode"),
    };

    if acc_type.is_ordered() {
        emit_barrier(ctx);
    }

    let base_addr = get_int_a32(ctx, rn as i32);
    let address = if immediate != 0 {
        let off = ctx.ctx.const_i32(immediate);
        ctx.ctx.add(base_addr, off)
    } else {
        ctx.ctx.copy(base_addr)
    };

    if size == DWORD_SIZE_LOG2 {
        let lo = get_int_a32(ctx, rt as i32);
        let lo = ctx.ctx.zero_extend32(OperandType::I64, lo);
        let hi = get_int_a32(ctx, rt2 as i32);
        let hi = ctx.ctx.zero_extend32(OperandType::I64, hi);

        // Endianness branching.
        let lbl_big_endian = ctx.ctx.label();
        let lbl_end = ctx.ctx.label();

        let e_flag = get_flag(ctx, PState::EFlag);
        ctx.ctx
            .branch_if_true(lbl_big_endian, e_flag, BasicBlockFrequency::Cold);

        // Little-endian: lo | (hi << 32).
        let shift = ctx.ctx.const_i32(32);
        let hi_shifted = ctx.ctx.shift_left(hi, shift);
        let le_result = ctx.ctx.bitwise_or(lo, hi_shifted);
        emit_store_exclusive(
            ctx,
            address,
            le_result,
            acc_type.is_exclusive(),
            size,
            rd as i32,
            true,
        );

        ctx.ctx.branch(lbl_end);

        ctx.ctx
            .mark_label(lbl_big_endian, BasicBlockFrequency::Cold);

        // Big-endian: hi | (lo << 32).
        let shift = ctx.ctx.const_i32(32);
        let lo_shifted = ctx.ctx.shift_left(lo, shift);
        let be_result = ctx.ctx.bitwise_or(hi, lo_shifted);
        emit_store_exclusive(
            ctx,
            address,
            be_result,
            acc_type.is_exclusive(),
            size,
            rd as i32,
            true,
        );

        ctx.ctx.mark_label(lbl_end, BasicBlockFrequency::Default);
    } else {
        let value = get_int_a32(ctx, rt as i32);
        let value = ctx.ctx.zero_extend32(OperandType::I64, value);
        emit_store_exclusive(
            ctx,
            address,
            value,
            acc_type.is_exclusive(),
            size,
            rd as i32,
            true,
        );
    }

    if acc_type.is_ordered() {
        emit_barrier(ctx);
    }
}

fn emit_barrier(ctx: &mut ArmEmitterContext) {
    ctx.ctx.memory_barrier();
}

#[cfg(test)]
mod tests {
    use crate::decoders::OpCodeTableArm32;
    use crate::intermediate_repr::Instruction;
    use crate::state::Aarch32Mode;
    use crate::translation::{ArmEmitterContext, CurrOp, emit_a32_instruction};

    const FULL_BARRIER: Instruction = Instruction::MemoryBarrier;
    /// What a barrier that never orders Store-Load is emitted as.
    const LIGHT_BARRIER: Instruction = if cfg!(target_arch = "x86_64") {
        Instruction::CompilerBarrier
    } else {
        FULL_BARRIER
    };

    /// `DMB` with the given option field, in the A32 encoding.
    const fn dmb(option: u32) -> u32 {
        0xF57F_F050 | option
    }

    /// `DSB` with the given option field, in the A32 encoding.
    const fn dsb(option: u32) -> u32 {
        0xF57F_F040 | option
    }

    /// `DMB` with the given option field, in the T32 encoding.
    const fn dmb_t32(option: u32) -> u32 {
        0xF3BF_8F50 | option
    }

    /// `DSB` with the given option field, in the T32 encoding.
    const fn dsb_t32(option: u32) -> u32 {
        0xF3BF_8F40 | option
    }

    /// The barriers among the IR operations emitted for the instruction `word`. A
    /// T32 one has its first halfword in the upper half.
    fn ir_barriers_for(table: &OpCodeTableArm32, word: u32, is_thumb: bool) -> Vec<Instruction> {
        let (inst, emitter) = if is_thumb {
            table.decode_thumb_with_emitter(0, word.rotate_left(16))
        } else {
            table.decode_a32_with_emitter(0, word)
        };
        let mut ctx = ArmEmitterContext::new(0, true, false, Aarch32Mode::User, false);
        ctx.curr_op = Some(CurrOp::from_a32_inst(inst));
        emit_a32_instruction(&mut ctx, emitter);

        let cfg = ctx.ctx.into_control_flow_graph();
        let mut barriers = Vec::new();
        for block_id in cfg.iter_blocks() {
            let mut op_id = cfg.block(block_id).operations_first;
            while !op_id.is_none() {
                let op = cfg.operation(op_id);
                if matches!(
                    op.instruction,
                    Instruction::CompilerBarrier | Instruction::MemoryBarrier
                ) {
                    barriers.push(op.instruction);
                }
                op_id = op.list_next;
            }
        }
        barriers
    }

    #[test]
    fn only_store_load_barriers_are_full_barriers() {
        let table = OpCodeTableArm32::new();
        for option in 0..16 {
            let expected = match option & 0b11 {
                0b01 | 0b10 => LIGHT_BARRIER,
                _ => FULL_BARRIER,
            };
            for (word, is_thumb) in [(dmb(option), false), (dmb_t32(option), true)] {
                assert_eq!(
                    ir_barriers_for(&table, word, is_thumb),
                    [expected],
                    "{word:#010x}"
                );
            }
            // A `DSB` stays a full barrier whatever access types it names.
            for (word, is_thumb) in [(dsb(option), false), (dsb_t32(option), true)] {
                assert_eq!(
                    ir_barriers_for(&table, word, is_thumb),
                    [FULL_BARRIER],
                    "{word:#010x}"
                );
            }
        }
    }

    #[test]
    fn ordered_loads_need_no_full_barrier_but_ordered_stores_do() {
        let table = OpCodeTableArm32::new();
        for (word, is_thumb, name) in [
            (0xE190_1C9F, false, "LDA R1, [R0]"),
            (0xE1D0_1C9F, false, "LDAB R1, [R0]"),
            (0xE1F0_1C9F, false, "LDAH R1, [R0]"),
            (0xE190_1E9F, false, "LDAEX R1, [R0]"),
            (0xE1D0_1E9F, false, "LDAEXB R1, [R0]"),
            (0xE1F0_1E9F, false, "LDAEXH R1, [R0]"),
            (0xE1B0_2E9F, false, "LDAEXD R2, R3, [R0]"),
            (0xE8D0_1FAF, true, "LDA.W R1, [R0]"),
            (0xE8D0_1FEF, true, "LDAEX.W R1, [R0]"),
            (0xE8D0_23FF, true, "LDAEXD.W R2, R3, [R0]"),
        ] {
            assert_eq!(
                ir_barriers_for(&table, word, is_thumb),
                [LIGHT_BARRIER],
                "{name}"
            );
        }

        assert_eq!(
            ir_barriers_for(&table, 0xE190_1F9F, false),
            [],
            "LDREX R1, [R0]"
        );
        // The barrier behind `STL` is what orders a later `LDA` after it.
        assert_eq!(
            ir_barriers_for(&table, 0xE180_FC91, false),
            [FULL_BARRIER, FULL_BARRIER],
            "STL R1, [R0]"
        );
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn only_store_load_barriers_emit_mfence() {
        const BX_LR: u32 = 0xE12F_FF1E;
        const MFENCE: [u8; 3] = [0x0F, 0xAE, 0xF0];

        let translator = crate::translation::Translator::new();
        for (name, inst, expected) in [
            ("LDA", 0xE190_1C9F, 0),
            ("LDAEX", 0xE190_1E9F, 0),
            ("LDAEXD", 0xE1B0_2E9F, 0),
            ("DMB ISHLD", dmb(9), 0),
            ("DMB ISHST", dmb(10), 0),
            ("DMB ISH", dmb(11), 1),
            ("DSB SY", dsb(15), 1),
        ] {
            for high_cq in [false, true] {
                let code = [inst, BX_LR];
                let func = translator
                    .translate_a32_function(0, false, high_cq, |addr| {
                        code.get(usize::try_from(addr / 4).ok()?).copied()
                    })
                    .expect("translation succeeds");
                let count = func
                    .code_bytes()
                    .windows(MFENCE.len())
                    .filter(|bytes| *bytes == MFENCE)
                    .count();
                assert_eq!(count, expected, "{name} high_cq={high_cq}");
            }
        }
    }
}
