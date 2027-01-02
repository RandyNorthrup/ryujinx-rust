// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! IR instruction opcodes.

use bitflags::bitflags;

bitflags! {
    /// IR instruction opcode.
    ///
    /// Lower 16 bits hold the opcode, upper bits hold type modifiers.
    #[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
    pub struct Instruction: u32 {
        // -- Type modifiers (upper bits) --
        /// 32-bit float modifier.
        const FP32 = 1 << 16;
        /// 64-bit float modifier.
        const FP64 = 1 << 17;

        // -- Opcodes (lower 16 bits) --
        /// Absolute value.
        const ABSOLUTE = 1;
        /// Addition.
        const ADD = 2;
        /// Atomic add.
        const ATOMIC_ADD = 3;
        /// Atomic bitwise AND.
        const ATOMIC_AND = 4;
        /// Atomic compare-and-swap.
        const ATOMIC_COMPARE_AND_SWAP = 5;
        /// Atomic signed minimum.
        const ATOMIC_MIN_S32 = 6;
        /// Atomic unsigned minimum.
        const ATOMIC_MIN_U32 = 7;
        /// Atomic signed maximum.
        const ATOMIC_MAX_S32 = 8;
        /// Atomic unsigned maximum.
        const ATOMIC_MAX_U32 = 9;
        /// Atomic bitwise OR.
        const ATOMIC_OR = 10;
        /// Atomic swap.
        const ATOMIC_SWAP = 11;
        /// Atomic bitwise XOR.
        const ATOMIC_XOR = 12;
        /// Subgroup ballot.
        const BALLOT = 13;
        /// Execution barrier.
        const BARRIER = 14;
        /// Population count.
        const BIT_COUNT = 15;
        /// Signed bitfield extract.
        const BITFIELD_EXTRACT_S32 = 16;
        /// Unsigned bitfield extract.
        const BITFIELD_EXTRACT_U32 = 17;
        /// Bitfield insert.
        const BITFIELD_INSERT = 18;
        /// Bitfield reverse.
        const BITFIELD_REVERSE = 19;
        /// Bitwise AND.
        const BITWISE_AND = 20;
        /// Bitwise XOR.
        const BITWISE_EXCLUSIVE_OR = 21;
        /// Bitwise NOT.
        const BITWISE_NOT = 22;
        /// Bitwise OR.
        const BITWISE_OR = 23;
        /// Unconditional branch.
        const BRANCH = 24;
        /// Branch if false.
        const BRANCH_IF_FALSE = 25;
        /// Branch if true.
        const BRANCH_IF_TRUE = 26;
        /// Function call.
        const CALL = 27;
        /// Ceiling.
        const CEILING = 28;
        /// Clamp (signed).
        const CLAMP = 29;
        /// Clamp (unsigned).
        const CLAMP_U32 = 30;
        /// Debug comment.
        const COMMENT = 31;
        /// Compare equal.
        const COMPARE_EQUAL = 32;
        /// Compare greater than.
        const COMPARE_GREATER = 33;
        /// Compare greater or equal.
        const COMPARE_GREATER_OR_EQUAL = 34;
        /// Compare greater or equal (unsigned).
        const COMPARE_GREATER_OR_EQUAL_U32 = 35;
        /// Compare greater (unsigned).
        const COMPARE_GREATER_U32 = 36;
        /// Compare less than.
        const COMPARE_LESS = 37;
        /// Compare less or equal.
        const COMPARE_LESS_OR_EQUAL = 38;
        /// Compare less or equal (unsigned).
        const COMPARE_LESS_OR_EQUAL_U32 = 39;
        /// Compare less (unsigned).
        const COMPARE_LESS_U32 = 40;
        /// Compare not equal.
        const COMPARE_NOT_EQUAL = 41;
        /// Conditional select (ternary).
        const CONDITIONAL_SELECT = 42;
        /// Convert FP32 to FP64.
        const CONVERT_FP32_TO_FP64 = 43;
        /// Convert FP64 to FP32.
        const CONVERT_FP64_TO_FP32 = 44;
        /// Convert FP32 to S32.
        const CONVERT_FP32_TO_S32 = 45;
        /// Convert FP32 to U32.
        const CONVERT_FP32_TO_U32 = 46;
        /// Convert FP64 to S32.
        const CONVERT_FP64_TO_S32 = 47;
        /// Convert FP64 to U32.
        const CONVERT_FP64_TO_U32 = 48;
        /// Convert S32 to FP32.
        const CONVERT_S32_TO_FP32 = 49;
        /// Convert S32 to FP64.
        const CONVERT_S32_TO_FP64 = 50;
        /// Convert U32 to FP32.
        const CONVERT_U32_TO_FP32 = 51;
        /// Convert U32 to FP64.
        const CONVERT_U32_TO_FP64 = 52;
        /// Copy value.
        const COPY = 53;
        /// Cosine.
        const COSINE = 54;
        /// Partial derivative X.
        const DDX = 55;
        /// Partial derivative Y.
        const DDY = 56;
        /// Discard fragment.
        const DISCARD = 57;
        /// Division.
        const DIVIDE = 58;
        /// Emit vertex (geometry shader).
        const EMIT_VERTEX = 59;
        /// End primitive (geometry shader).
        const END_PRIMITIVE = 60;
        /// Base-2 exponent.
        const EXPONENT_B2 = 61;
        /// Fragment shader interlock begin.
        const FSI_BEGIN = 62;
        /// Fragment shader interlock end.
        const FSI_END = 63;
        /// Find least significant bit.
        const FIND_LSB = 64;
        /// Find most significant bit (signed).
        const FIND_MSB_S32 = 65;
        /// Find most significant bit (unsigned).
        const FIND_MSB_U32 = 66;
        /// Floor.
        const FLOOR = 67;
        /// Fused multiply-add.
        const FUSED_MULTIPLY_ADD = 68;
        /// Group memory barrier.
        const GROUP_MEMORY_BARRIER = 69;
        /// Image load.
        const IMAGE_LOAD = 70;
        /// Image store.
        const IMAGE_STORE = 71;
        /// Image atomic operation.
        const IMAGE_ATOMIC = 72;
        /// Float NaN check.
        const IS_NAN = 73;
        /// Load from memory.
        const LOAD = 74;
        /// Texture level of detail query.
        const LOD = 75;
        /// Base-2 logarithm.
        const LOGARITHM_B2 = 76;
        /// Logical AND.
        const LOGICAL_AND = 77;
        /// Logical XOR.
        const LOGICAL_EXCLUSIVE_OR = 78;
        /// Logical NOT.
        const LOGICAL_NOT = 79;
        /// Logical OR.
        const LOGICAL_OR = 80;
        /// Loop break.
        const LOOP_BREAK = 81;
        /// Loop continue.
        const LOOP_CONTINUE = 82;
        /// Mark label.
        const MARK_LABEL = 83;
        /// Maximum.
        const MAXIMUM = 84;
        /// Maximum (unsigned).
        const MAXIMUM_U32 = 85;
        /// Memory barrier.
        const MEMORY_BARRIER = 86;
        /// Minimum.
        const MINIMUM = 87;
        /// Minimum (unsigned).
        const MINIMUM_U32 = 88;
        /// Modulo.
        const MODULO = 89;
        /// Multiply.
        const MULTIPLY = 90;
        /// Multiply high (signed).
        const MULTIPLY_HIGH_S32 = 91;
        /// Multiply high (unsigned).
        const MULTIPLY_HIGH_U32 = 92;
        /// Negate.
        const NEGATE = 93;
        /// Pack double from two 32-bit values.
        const PACK_DOUBLE_2X32 = 94;
        /// Pack half from two 16-bit values.
        const PACK_HALF_2X16 = 95;
        /// Reciprocal square root.
        const RECIPROCAL_SQUARE_ROOT = 96;
        /// Return.
        const RETURN = 97;
        /// Round to nearest.
        const ROUND = 98;
        /// Shift left.
        const SHIFT_LEFT = 99;
        /// Arithmetic shift right.
        const SHIFT_RIGHT_S32 = 100;
        /// Logical shift right.
        const SHIFT_RIGHT_U32 = 101;
        /// Subgroup shuffle.
        const SHUFFLE = 102;
        /// Subgroup shuffle down.
        const SHUFFLE_DOWN = 103;
        /// Subgroup shuffle up.
        const SHUFFLE_UP = 104;
        /// Subgroup shuffle xor.
        const SHUFFLE_XOR = 105;
        /// Sine.
        const SINE = 106;
        /// Square root.
        const SQUARE_ROOT = 107;
        /// Store to memory.
        const STORE = 108;
        /// Subtraction.
        const SUBTRACT = 109;
        /// Swizzle add.
        const SWIZZLE_ADD = 110;
        /// Texture sample.
        const TEXTURE_SAMPLE = 111;
        /// Texture query samples.
        const TEXTURE_QUERY_SAMPLES = 112;
        /// Texture query size.
        const TEXTURE_QUERY_SIZE = 113;
        /// Truncate.
        const TRUNCATE = 114;
        /// Unpack double to two 32-bit values.
        const UNPACK_DOUBLE_2X32 = 115;
        /// Unpack half to two 16-bit values.
        const UNPACK_HALF_2X16 = 116;
        /// Extract vector component.
        const VECTOR_EXTRACT = 117;
        /// Subgroup vote all.
        const VOTE_ALL = 118;
        /// Subgroup vote all equal.
        const VOTE_ALL_EQUAL = 119;
        /// Subgroup vote any.
        const VOTE_ANY = 120;
        /// Warp-cooperative half-precision matrix multiply-add (`HMMA`).
        const HMMA = 121;
        /// Warp-cooperative integer matrix multiply-add (`IMMA`).
        const IMMA = 122;
        /// Warp-cooperative 8x8 half-matrix transpose (`MOVM`).
        const MOVM = 123;
        /// Subgroup quad broadcast (`OpGroupNonUniformQuadBroadcast` / `subgroupQuadBroadcast`).
        const SHUFFLE_QUAD_BROADCAST = 124;
        /// Subgroup execution + workgroup-memory barrier (`OpControlBarrier(Subgroup, Workgroup, WorkgroupMemory|AcquireRelease)`).
        const SUBGROUP_BARRIER = 125;
        /// Demote fragment to a helper invocation. Execution continues after it.
        const DEMOTE = 126;
        /// Subgroup quad swap (`OpGroupNonUniformQuadSwap`). The second source is the
        /// constant direction: 0 is horizontal, 1 vertical and 2 diagonal.
        const SHUFFLE_QUAD_SWAP = 127;
        /// Addition of two packed FP16 pairs. Like the other `HALF2` operations it takes
        /// raw 32-bit words and a constant `Half2Flags` as the last source. Only the
        /// SPIR-V backend implements them.
        const HALF2_ADD = 128;
        /// Multiplication of two packed FP16 pairs.
        const HALF2_MUL = 129;
        /// Fused multiply-add of three packed FP16 pairs.
        const HALF2_FMA = 130;
        /// Combines the values of all active lanes of the subgroup. The operation index is
        /// the opcode of the instruction that combines two values. Only the SPIR-V backend
        /// implements it.
        const SUBGROUP_REDUCE = 131;
    }
}

/// Opcode mask (lower 16 bits).
pub const INSTRUCTION_MASK: u32 = 0xFFFF;

/// Number of opcodes (sentinel value).
#[allow(dead_code)]
pub const INSTRUCTION_COUNT: u32 = 132;

impl Instruction {
    /// Get the base opcode without type modifiers.
    #[must_use]
    pub const fn opcode(self) -> u32 {
        self.bits() & INSTRUCTION_MASK
    }

    /// Whether this is an atomic operation.
    #[must_use]
    pub fn is_atomic(self) -> bool {
        let op = self.opcode();
        (3..=12).contains(&op) // AtomicAdd..AtomicXor
    }

    /// Whether this is a comparison operation.
    #[must_use]
    pub fn is_comparison(self) -> bool {
        let op = self.opcode();
        (32..=41).contains(&op) // CompareEqual..CompareNotEqual
    }

    /// Whether this is a texture query operation.
    #[must_use]
    pub const fn is_texture_query(self) -> bool {
        let op = self.opcode();
        op == Self::LOD.bits()
            || op == Self::TEXTURE_QUERY_SAMPLES.bits()
            || op == Self::TEXTURE_QUERY_SIZE.bits()
    }

    /// Whether this is an image operation.
    #[must_use]
    pub const fn is_image(self) -> bool {
        let op = self.opcode();
        op == Self::IMAGE_LOAD.bits()
            || op == Self::IMAGE_STORE.bits()
            || op == Self::IMAGE_ATOMIC.bits()
    }

    /// Whether this is an image store.
    #[must_use]
    pub const fn is_image_store(self) -> bool {
        let op = self.opcode();
        op == Self::IMAGE_STORE.bits() || op == Self::IMAGE_ATOMIC.bits()
    }
}
