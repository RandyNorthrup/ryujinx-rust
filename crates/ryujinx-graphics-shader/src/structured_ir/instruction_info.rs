// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! Instruction type information table.
//!
//! Maps each IR instruction to the types of its destination and source
//! operands.  Used during structuring and code generation to determine
//! variable types.

#![allow(
    clippy::missing_const_for_fn,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::items_after_statements
)]

use crate::ir::{INSTRUCTION_COUNT, Instruction};
use crate::translation::aggregate_type::AggregateType;

/// Destination and source type info for one instruction.
#[derive(Debug, Clone)]
struct InstInfo {
    dest_type: AggregateType,
    src_types: &'static [AggregateType],
}

/// Static type table indexed by instruction opcode.
static INFO_TABLE: std::sync::LazyLock<Vec<InstInfo>> = std::sync::LazyLock::new(|| {
    let cap = INSTRUCTION_COUNT as usize;
    let mut tbl = Vec::with_capacity(cap);
    tbl.resize_with(cap, || InstInfo {
        dest_type: AggregateType::VOID,
        src_types: &[],
    });

    macro_rules! add {
        ($inst:expr, $dest:expr $(, $src:expr)* $(,)?) => {
            tbl[$inst.bits() as usize] = InstInfo {
                dest_type: $dest,
                src_types: &[$($src),*],
            };
        };
    }

    use AggregateType as T;
    use Instruction as I;

    add!(I::ATOMIC_ADD, T::U32, T::S32, T::S32, T::U32);
    add!(I::ATOMIC_AND, T::U32, T::S32, T::S32, T::U32);
    add!(
        I::ATOMIC_COMPARE_AND_SWAP,
        T::U32,
        T::S32,
        T::S32,
        T::U32,
        T::U32
    );
    add!(I::ATOMIC_MAX_S32, T::S32, T::S32, T::S32, T::S32);
    add!(I::ATOMIC_MAX_U32, T::U32, T::S32, T::S32, T::U32);
    add!(I::ATOMIC_MIN_S32, T::S32, T::S32, T::S32, T::S32);
    add!(I::ATOMIC_MIN_U32, T::U32, T::S32, T::S32, T::U32);
    add!(I::ATOMIC_OR, T::U32, T::S32, T::S32, T::U32);
    add!(I::ATOMIC_SWAP, T::U32, T::S32, T::S32, T::U32);
    add!(I::ATOMIC_XOR, T::U32, T::S32, T::S32, T::U32);
    add!(I::ABSOLUTE, T::S32, T::S32); // Scalar -> resolved below
    add!(I::ADD, T::S32, T::S32, T::S32);
    add!(I::BALLOT, T::U32, T::BOOL);
    add!(I::BIT_COUNT, T::S32, T::S32);
    add!(I::BITFIELD_EXTRACT_S32, T::S32, T::S32, T::S32, T::S32);
    add!(I::BITFIELD_EXTRACT_U32, T::U32, T::U32, T::S32, T::S32);
    add!(I::BITFIELD_INSERT, T::S32, T::S32, T::S32, T::S32, T::S32);
    add!(I::BITFIELD_REVERSE, T::S32, T::S32);
    add!(I::BITWISE_AND, T::S32, T::S32, T::S32);
    add!(I::BITWISE_EXCLUSIVE_OR, T::S32, T::S32, T::S32);
    add!(I::BITWISE_NOT, T::S32, T::S32);
    add!(I::BITWISE_OR, T::S32, T::S32, T::S32);
    add!(I::BRANCH_IF_TRUE, T::VOID, T::BOOL);
    add!(I::BRANCH_IF_FALSE, T::VOID, T::BOOL);
    add!(I::CALL, T::S32); // Scalar
    add!(I::CEILING, T::S32, T::S32, T::S32); // Scalar
    add!(I::CLAMP, T::S32, T::S32, T::S32, T::S32);
    add!(I::CLAMP_U32, T::U32, T::U32, T::U32, T::U32);
    add!(I::COMPARE_EQUAL, T::BOOL, T::S32, T::S32);
    add!(I::COMPARE_GREATER, T::BOOL, T::S32, T::S32);
    add!(I::COMPARE_GREATER_OR_EQUAL, T::BOOL, T::S32, T::S32);
    add!(I::COMPARE_GREATER_OR_EQUAL_U32, T::BOOL, T::U32, T::U32);
    add!(I::COMPARE_GREATER_U32, T::BOOL, T::U32, T::U32);
    add!(I::COMPARE_LESS, T::BOOL, T::S32, T::S32);
    add!(I::COMPARE_LESS_OR_EQUAL, T::BOOL, T::S32, T::S32);
    add!(I::COMPARE_LESS_OR_EQUAL_U32, T::BOOL, T::U32, T::U32);
    add!(I::COMPARE_LESS_U32, T::BOOL, T::U32, T::U32);
    add!(I::COMPARE_NOT_EQUAL, T::BOOL, T::S32, T::S32);
    add!(I::CONDITIONAL_SELECT, T::S32, T::BOOL, T::S32, T::S32);
    add!(I::CONVERT_FP32_TO_FP64, T::FP64, T::FP32);
    add!(I::CONVERT_FP64_TO_FP32, T::FP32, T::FP64);
    add!(I::CONVERT_FP32_TO_S32, T::S32, T::FP32);
    add!(I::CONVERT_FP32_TO_U32, T::U32, T::FP32);
    add!(I::CONVERT_FP64_TO_S32, T::S32, T::FP64);
    add!(I::CONVERT_FP64_TO_U32, T::U32, T::FP64);
    add!(I::CONVERT_S32_TO_FP32, T::FP32, T::S32);
    add!(I::CONVERT_S32_TO_FP64, T::FP64, T::S32);
    add!(I::CONVERT_U32_TO_FP32, T::FP32, T::U32);
    add!(I::CONVERT_U32_TO_FP64, T::FP64, T::U32);
    add!(I::COSINE, T::S32, T::S32);
    add!(I::DDX, T::FP32, T::FP32);
    add!(I::DDY, T::FP32, T::FP32);
    add!(I::DIVIDE, T::S32, T::S32, T::S32);
    add!(I::EXPONENT_B2, T::S32, T::S32);
    add!(I::FIND_LSB, T::S32, T::S32);
    add!(I::FIND_MSB_S32, T::S32, T::S32);
    add!(I::FIND_MSB_U32, T::S32, T::U32);
    add!(I::FLOOR, T::S32, T::S32);
    add!(I::FUSED_MULTIPLY_ADD, T::S32, T::S32, T::S32, T::S32);
    add!(I::IMAGE_LOAD, T::FP32);
    add!(I::IMAGE_STORE, T::VOID);
    add!(I::IMAGE_ATOMIC, T::S32);
    add!(I::IS_NAN, T::BOOL, T::S32);
    add!(I::LOAD, T::FP32);
    add!(I::LOD, T::FP32);
    add!(I::LOGARITHM_B2, T::S32, T::S32);
    add!(I::LOGICAL_AND, T::BOOL, T::BOOL, T::BOOL);
    add!(I::LOGICAL_EXCLUSIVE_OR, T::BOOL, T::BOOL, T::BOOL);
    add!(I::LOGICAL_NOT, T::BOOL, T::BOOL);
    add!(I::LOGICAL_OR, T::BOOL, T::BOOL, T::BOOL);
    add!(I::MAXIMUM, T::S32, T::S32, T::S32);
    add!(I::MAXIMUM_U32, T::U32, T::U32, T::U32);
    add!(I::MINIMUM, T::S32, T::S32, T::S32);
    add!(I::MINIMUM_U32, T::U32, T::U32, T::U32);
    add!(I::MODULO, T::S32, T::S32, T::S32);
    add!(I::MULTIPLY, T::S32, T::S32, T::S32);
    add!(I::MULTIPLY_HIGH_S32, T::S32, T::S32, T::S32);
    add!(I::MULTIPLY_HIGH_U32, T::U32, T::U32, T::U32);
    add!(I::NEGATE, T::S32, T::S32);
    add!(I::PACK_DOUBLE_2X32, T::FP64, T::U32, T::U32);
    add!(I::PACK_HALF_2X16, T::U32, T::FP32, T::FP32);
    add!(I::RECIPROCAL_SQUARE_ROOT, T::S32, T::S32);
    add!(I::RETURN, T::VOID, T::U32);
    add!(I::ROUND, T::S32, T::S32);
    add!(I::SHIFT_LEFT, T::S32, T::S32, T::S32);
    add!(I::SHIFT_RIGHT_S32, T::S32, T::S32, T::S32);
    add!(I::SHIFT_RIGHT_U32, T::U32, T::U32, T::S32);
    add!(I::SHUFFLE, T::FP32, T::FP32, T::U32);
    add!(I::SHUFFLE_DOWN, T::FP32, T::FP32, T::U32);
    add!(I::SHUFFLE_UP, T::FP32, T::FP32, T::U32);
    add!(I::SHUFFLE_XOR, T::FP32, T::FP32, T::U32);
    add!(I::SHUFFLE_QUAD_BROADCAST, T::FP32, T::FP32, T::U32);
    add!(I::SHUFFLE_QUAD_SWAP, T::FP32, T::FP32, T::U32);
    add!(I::SINE, T::S32, T::S32);
    add!(I::SQUARE_ROOT, T::S32, T::S32);
    add!(I::STORE, T::VOID);
    add!(I::SUBTRACT, T::S32, T::S32, T::S32);
    add!(I::SWIZZLE_ADD, T::FP32, T::FP32, T::FP32, T::S32);
    add!(I::TEXTURE_SAMPLE, T::FP32);
    add!(I::TEXTURE_QUERY_SAMPLES, T::S32, T::S32);
    add!(I::TEXTURE_QUERY_SIZE, T::S32, T::S32, T::S32);
    add!(I::TRUNCATE, T::S32, T::S32);
    add!(I::UNPACK_DOUBLE_2X32, T::U32, T::FP64);
    add!(I::UNPACK_HALF_2X16, T::FP32, T::U32);
    add!(I::HALF2_ADD, T::U32, T::U32, T::U32, T::U32);
    add!(I::HALF2_MUL, T::U32, T::U32, T::U32, T::U32);
    add!(I::HALF2_FMA, T::U32, T::U32, T::U32, T::U32, T::U32);
    add!(I::SUBGROUP_REDUCE, T::U32, T::U32);
    add!(I::VECTOR_EXTRACT, T::S32, T::VECTOR4, T::S32);
    add!(I::VOTE_ALL, T::BOOL, T::BOOL);
    add!(I::VOTE_ALL_EQUAL, T::BOOL, T::BOOL);
    add!(I::VOTE_ANY, T::BOOL, T::BOOL);
    add!(I::HMMA, T::S32);
    add!(I::IMMA, T::S32);
    add!(I::MOVM, T::S32, T::S32);

    tbl
});

/// Instruction type information queries.
pub struct InstructionInfo;

impl InstructionInfo {
    /// Returns the destination variable type for the given instruction.
    ///
    /// For "scalar" typed instructions the FP32/FP64 modifier bits
    /// determine the concrete type; otherwise S32 is assumed.
    #[must_use]
    pub fn get_dest_var_type(inst: Instruction) -> AggregateType {
        let entry = &INFO_TABLE[inst.opcode() as usize];
        Self::resolve_scalar(entry.dest_type, inst)
    }

    /// Returns the source variable type for the given instruction at `index`.
    ///
    /// Texture/image and load/store instructions return FP32 or S32 for all
    /// sources regardless of the table entry.
    #[must_use]
    pub fn get_src_var_type(inst: Instruction, index: usize) -> AggregateType {
        // NOTE: matches C# TODO -- always returns FP32 for tex/image sources.
        let op = inst.opcode();
        if op == Instruction::IMAGE_LOAD.bits()
            || op == Instruction::IMAGE_STORE.bits()
            || op == Instruction::IMAGE_ATOMIC.bits()
            || op == Instruction::LOD.bits()
            || op == Instruction::TEXTURE_SAMPLE.bits()
        {
            return AggregateType::FP32;
        }
        if op == Instruction::CALL.bits()
            || op == Instruction::LOAD.bits()
            || op == Instruction::STORE.bits()
            || inst.is_atomic()
        {
            return AggregateType::S32;
        }

        let entry = &INFO_TABLE[inst.opcode() as usize];
        if index < entry.src_types.len() {
            Self::resolve_scalar(entry.src_types[index], inst)
        } else {
            AggregateType::S32
        }
    }

    /// Returns `true` if the instruction has exactly one source.
    #[must_use]
    pub fn is_unary(inst: Instruction) -> bool {
        let op = inst.opcode();
        if op == Instruction::COPY.bits() {
            return true;
        }
        if op == Instruction::TEXTURE_SAMPLE.bits() {
            return false;
        }
        let entry = &INFO_TABLE[op as usize];
        entry.src_types.len() == 1
    }

    /// Resolves the "Scalar" sentinel to a concrete type based on
    /// the instruction's FP32/FP64 modifier bits.
    fn resolve_scalar(ty: AggregateType, inst: Instruction) -> AggregateType {
        // In the C# code, AggregateType.Scalar is a sentinel.  We use S32
        // as the sentinel in the table (since there is no separate Scalar
        // variant in the Rust bitflags).  We detect "scalar" entries by
        // checking the table stored S32 and the instruction is one of the
        // Scalar-typed ops (Absolute, Add, Ceiling, Clamp, etc.).
        //
        // For instructions that genuinely return S32 this is a no-op.
        assert!(
            ty != AggregateType::VOID,
            "Invalid operand for instruction {inst:?}"
        );
        // If the type is already specific (FP32, FP64, BOOL, U32) return it.
        if ty != AggregateType::S32 {
            return ty;
        }
        // S32 might be the "Scalar" sentinel -- check modifier bits.
        if inst.contains(Instruction::FP32) {
            AggregateType::FP32
        } else if inst.contains(Instruction::FP64) {
            AggregateType::FP64
        } else {
            AggregateType::S32
        }
    }
}
