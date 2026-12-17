// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! Compute Queue Meta Data (QMD) enums.

/// Type of dependent Queue Meta Data.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum DependentQmdType {
    /// Queue type.
    Queue = 0,
    /// Grid type.
    Grid = 1,
}

/// Release memory barrier type.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum ReleaseMembarType {
    /// No barrier.
    FeNone = 0,
    /// System memory barrier.
    FeSysmembar = 1,
}

/// CWD memory barrier type.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum CwdMembarType {
    /// No barrier.
    L1None = 0,
    /// System memory barrier.
    L1Sysmembar = 1,
    /// Memory barrier.
    L1Membar = 2,
}

/// NaN behavior of 32-bit float operations.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum Fp32NanBehavior {
    /// Legacy NaN behavior.
    Legacy = 0,
    /// FP64-compatible NaN behavior.
    Fp64Compatible = 1,
}

/// NaN behavior of 32-bit float to integer conversion.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum Fp32F2iNanBehavior {
    /// NaN converts to zero.
    PassZero = 0,
    /// NaN converts to indefinite.
    PassIndefinite = 1,
}

/// API visible call limit.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum ApiVisibleCallLimit {
    /// 32 calls.
    Limit32 = 0,
    /// No check.
    NoCheck = 1,
}

/// Shared memory bank mapping mode.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum SharedMemoryBankMapping {
    /// 4 bytes per bank.
    FourBytesPerBank = 0,
    /// 8 bytes per bank.
    EightBytesPerBank = 1,
}

/// Denormal behavior of 32-bit float narrowing instructions.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum Fp32NarrowInstruction {
    /// Keep denormals.
    KeepDenorms = 0,
    /// Flush denormals to zero.
    FlushDenorms = 1,
}

/// L1 cache configuration.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum L1Configuration {
    /// 16 KB directly addressable memory.
    DirectlyAddressableMemorySize16kb = 0,
    /// 32 KB directly addressable memory.
    DirectlyAddressableMemorySize32kb = 1,
    /// 48 KB directly addressable memory.
    DirectlyAddressableMemorySize48kb = 2,
}

/// Reduction operation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum ReductionOp {
    /// Add.
    RedAdd = 0,
    /// Minimum.
    RedMin = 1,
    /// Maximum.
    RedMax = 2,
    /// Increment.
    RedInc = 3,
    /// Decrement.
    RedDec = 4,
    /// Bitwise AND.
    RedAnd = 5,
    /// Bitwise OR.
    RedOr = 6,
    /// Bitwise XOR.
    RedXor = 7,
}

/// Reduction format.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum ReductionFormat {
    /// Unsigned 32-bit.
    Unsigned32 = 0,
    /// Signed 32-bit.
    Signed32 = 1,
}

/// Structure size in words.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum StructureSize {
    /// Four words.
    FourWords = 0,
    /// One word.
    OneWord = 1,
}
