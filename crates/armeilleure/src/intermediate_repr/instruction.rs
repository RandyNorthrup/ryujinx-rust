// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! IR instruction opcodes.

/// Operation selector for [`Instruction::AtomicRmw`], [`Instruction::AtomicRmw16`],
/// and [`Instruction::AtomicRmw8`], carried in source operand 2 as an `I32` constant.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum AtomicRmwOp {
    /// Atomic addition (`old + val`, returns `old`).
    Add = 0,
    /// Atomic swap (`val`, returns `old`).
    Xchg = 1,
    /// Atomic bitwise AND (`old & val`, returns `old`).
    And = 2,
    /// Atomic bitwise OR (`old | val`, returns `old`).
    Or = 3,
    /// Atomic bitwise XOR (`old ^ val`, returns `old`).
    Xor = 4,
}

impl AtomicRmwOp {
    /// Decode an [`AtomicRmwOp`] from its constant operand discriminant.
    #[must_use]
    pub const fn from_u64(val: u64) -> Option<Self> {
        match val {
            0 => Some(Self::Add),
            1 => Some(Self::Xchg),
            2 => Some(Self::And),
            3 => Some(Self::Or),
            4 => Some(Self::Xor),
            _ => None,
        }
    }
}

/// Intermediate representation instruction opcode.
///
/// All opcodes up to (but not including) [`Extended`](Self::Extended) are "simple"
/// instructions handled directly by the register allocator and code generator.
/// [`Extended`](Self::Extended) is a sentinel that signals "look at the
/// [`Intrinsic`](super::Intrinsic) field for the real operation".
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u16)]
pub enum Instruction {
    /// Integer addition.
    Add = 0,
    /// Atomic read-modify-write (32/64-bit). Sources: `[address, operand, rmw_op]`.
    AtomicRmw,
    /// Atomic read-modify-write (16-bit). Sources: `[address, operand, rmw_op]`.
    AtomicRmw16,
    /// Atomic read-modify-write (8-bit). Sources: `[address, operand, rmw_op]`.
    AtomicRmw8,
    /// Bitwise AND.
    BitwiseAnd,
    /// Bitwise XOR.
    BitwiseExclusiveOr,
    /// Bitwise NOT (one's complement).
    BitwiseNot,
    /// Bitwise OR.
    BitwiseOr,
    /// Conditional branch (compares two operands).
    BranchIf,
    /// Byte-swap (endianness reversal).
    ByteSwap,
    /// Subroutine call.
    Call,
    /// Integer or float comparison.
    Compare,
    /// Atomic compare-and-swap (32/64-bit).
    CompareAndSwap,
    /// Atomic compare-and-swap (16-bit).
    CompareAndSwap16,
    /// Atomic compare-and-swap (8-bit).
    CompareAndSwap8,
    /// Compiler-only memory barrier: no memory access may be reordered, merged or
    /// forwarded across it. Orders nothing in hardware on x86-64 (zero bytes of
    /// machine code); a full fence elsewhere.
    CompilerBarrier,
    /// Conditional select (`cond ? a : b`).
    ConditionalSelect,
    /// Truncate 64-bit integer to 32-bit.
    ConvertI64ToI32,
    /// Convert integer to floating point (signed).
    ConvertToFP,
    /// Convert integer to floating point (unsigned).
    ConvertToFPUI,
    /// Convert floating point to signed integer, saturating (NaN -> 0,
    /// out-of-range -> clamped). Truncates toward zero; the destination type
    /// selects the integer width. Matches `AArch64` `FCVTZS` semantics.
    ConvertToSIntSat,
    /// Convert floating point to unsigned integer, saturating (NaN -> 0,
    /// out-of-range -> clamped). Truncates toward zero. Matches `FCVTZU`.
    ConvertToUIntSat,
    /// Round a floating-point value to an integral value, keeping the FP type.
    /// Source 1 is a constant `fp_rounding_mode` selector (to-nearest, toward
    /// +inf/-inf/zero, or to-nearest-ties-away).
    FpRound,
    /// SSA copy (move between locals).
    Copy,
    /// Count leading zeros.
    CountLeadingZeros,
    /// Signed integer division.
    Divide,
    /// Unsigned integer division.
    DivideUI,
    /// Load value from memory (32/64-bit natural width).
    Load,
    /// Load 16-bit value from memory (zero-extended).
    Load16,
    /// Load 8-bit value from memory (zero-extended).
    Load8,
    /// Load a function argument from the calling convention slot.
    LoadArgument,
    /// Load a readonly field at constant byte offset (source 0) from `NativeContext`.
    LoadContextReadonly,
    /// Load the immutable guest-address-space host base pointer (`memory_base`).
    LoadMemoryBase,
    /// Full memory barrier / fence.
    MemoryBarrier,
    /// Integer multiplication.
    Multiply,
    /// Signed 64-bit multiply, return high 64 bits.
    Multiply64HighSI,
    /// Unsigned 64-bit multiply, return high 64 bits.
    Multiply64HighUI,
    /// Two's complement negate.
    Negate,
    /// Return from function.
    Return,
    /// Rotate right.
    RotateRight,
    /// Shift left.
    ShiftLeft,
    /// Arithmetic (signed) shift right.
    ShiftRightSI,
    /// Logical (unsigned) shift right.
    ShiftRightUI,
    /// Sign-extend from 16-bit.
    SignExtend16,
    /// Sign-extend from 32-bit.
    SignExtend32,
    /// Sign-extend from 8-bit.
    SignExtend8,
    /// Allocate stack space (returns pointer).
    StackAlloc,
    /// Store value to memory (32/64-bit natural width).
    Store,
    /// Store 16-bit value to memory.
    Store16,
    /// Store 8-bit value to memory.
    Store8,
    /// Integer subtraction.
    Subtract,
    /// Tail-call (jump to callee, reusing current frame).
    Tailcall,
    /// Create a scalar SIMD vector from a single element.
    VectorCreateScalar,
    /// Extract a 32/64-bit element from a vector.
    VectorExtract,
    /// Extract a 16-bit element from a vector.
    VectorExtract16,
    /// Extract an 8-bit element from a vector.
    VectorExtract8,
    /// Insert a 32/64-bit element into a vector.
    VectorInsert,
    /// Insert a 16-bit element into a vector.
    VectorInsert16,
    /// Insert an 8-bit element into a vector.
    VectorInsert8,
    /// Vector with all bits set to 1.
    VectorOne,
    /// Vector with all bits set to 0.
    VectorZero,
    /// Zero the upper 64 bits of a 128-bit vector.
    VectorZeroUpper64,
    /// Zero the upper 96 bits of a 128-bit vector.
    VectorZeroUpper96,
    /// Zero-extend from 16-bit.
    ZeroExtend16,
    /// Zero-extend from 32-bit.
    ZeroExtend32,
    /// Zero-extend from 8-bit.
    ZeroExtend8,

    // -- Register-allocator / codegen internal instructions --
    /// Mark a register as clobbered (used by the register allocator).
    Clobber,
    /// Extended instruction -- the real opcode is in the `Intrinsic` field.
    Extended,
    /// Fill (reload) a spilled value from its stack slot.
    Fill,
    /// Load a value from the guest CPU context struct.
    LoadFromContext,
    /// SSA phi-function (data-flow merge at control-flow join point).
    Phi,
    /// Spill a value to its stack slot.
    Spill,
    /// Spill a function argument to its stack slot.
    SpillArg,
    /// Store a value into the guest CPU context struct.
    StoreToContext,

    // -- Guest control flow --
    /// Call the guest function at source 0 natively. Execution continues after
    /// this operation only once the callee returns to the guest address in
    /// source 1 (a constant); any other outcome leaves the function.
    GuestCall,
    /// Guest function return to the address in source 0.
    GuestReturn,
    /// Jump to a case of a `switch`. Sources 0 and 1 are the index and the guest
    /// address to jump to, and the guest addresses of the cases (constants) follow.
    /// Successor 0 is the default and successor `i + 1` is case `i`, which is taken
    /// only if its index and its address both match.
    BranchTable,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn variant_count() {
        // The C# enum has 65 variants; this Cranelift backend adds 12 native ops
        // (`AtomicRmw`, `AtomicRmw16`, `AtomicRmw8`, `CompilerBarrier`,
        // `ConvertToSIntSat`, `ConvertToUIntSat`, `FpRound`, `LoadContextReadonly`,
        // `LoadMemoryBase`, `GuestCall`, `GuestReturn`, `BranchTable`) -> 77.
        assert_eq!(Instruction::BranchTable as u16 + 1, 77);
    }

    #[test]
    fn first_and_last() {
        assert_eq!(Instruction::Add as u16, 0);
        assert_eq!(Instruction::BranchTable as u16, 76);
    }

    #[test]
    fn extended_is_sentinel() {
        // Extended must come after all "simple" instructions.
        assert!(Instruction::Extended as u16 > Instruction::ZeroExtend8 as u16);
    }
}
