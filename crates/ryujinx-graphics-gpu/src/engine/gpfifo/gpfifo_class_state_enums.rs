// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! `GPFifo` engine class state enums, auto-generated from NVIDIA Maxwell definitions.

/// Semaphore operation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum SemaphoredOperation {
    /// Acquire semaphore.
    Acquire = 1,
    /// Release semaphore.
    Release = 2,
    /// Acquire if greater or equal.
    AcqGeq = 4,
    /// Acquire with AND.
    AcqAnd = 8,
    /// Reduction operation.
    Reduction = 16,
}

/// Semaphore acquire switch.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum SemaphoredAcquireSwitch {
    /// Disabled.
    Disabled = 0,
    /// Enabled.
    Enabled = 1,
}

/// Semaphore release WFI.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum SemaphoredReleaseWfi {
    /// Enabled.
    En = 0,
    /// Disabled.
    Dis = 1,
}

/// Semaphore release size.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum SemaphoredReleaseSize {
    /// 16 bytes.
    SixteenBytes = 0,
    /// 4 bytes.
    FourBytes = 1,
}

/// Semaphore reduction operation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum SemaphoredReduction {
    /// Minimum.
    Min = 0,
    /// Maximum.
    Max = 1,
    /// XOR.
    Xor = 2,
    /// AND.
    And = 3,
    /// OR.
    Or = 4,
    /// Add.
    Add = 5,
    /// Increment.
    Inc = 6,
    /// Decrement.
    Dec = 7,
}

/// Semaphore format.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum SemaphoredFormat {
    /// Signed.
    Signed = 0,
    /// Unsigned.
    Unsigned = 1,
}

/// TLB invalidate PDB scope.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum MemOpCTlbInvalidatePdb {
    /// One PDB.
    One = 0,
    /// All PDBs.
    All = 1,
}

/// TLB invalidate GPC mode.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum MemOpCTlbInvalidateGpc {
    /// Enable GPC invalidation.
    Enable = 0,
    /// Disable GPC invalidation.
    Disable = 1,
}

/// TLB invalidate memory target.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum MemOpCTlbInvalidateTarget {
    /// Video memory.
    VidMem = 0,
    /// Coherent system memory.
    SysMemCoherent = 2,
    /// Non-coherent system memory.
    SysMemNoncoherent = 3,
}

/// Memory operation D type.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum MemOpDOperation {
    /// Memory barrier.
    Membar = 5,
    /// MMU TLB invalidate.
    MmuTlbInvalidate = 9,
    /// L2 peer memory invalidate.
    L2PeermemInvalidate = 13,
    /// L2 system memory invalidate.
    L2SysmemInvalidate = 14,
    /// L2 clean comptags.
    L2CleanComptags = 15,
    /// L2 flush dirty.
    L2FlushDirty = 16,
}

/// Syncpoint B operation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum SyncpointbOperation {
    /// Wait.
    Wait = 0,
    /// Increment.
    Incr = 1,
}

/// Syncpoint B wait switch.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum SyncpointbWaitSwitch {
    /// Disabled.
    Dis = 0,
    /// Enabled.
    En = 1,
}

/// Wait-for-idle scope.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum WfiScope {
    /// Current SCG type.
    CurrentScgType = 0,
    /// All SCG types.
    All = 1,
}

/// Yield operation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum YieldOp {
    /// No operation.
    Nop = 0,
    /// PBDMA timeslice yield.
    PbdmaTimeslice = 1,
    /// Runlist timeslice yield.
    RunlistTimeslice = 2,
    /// TSG yield.
    Tsg = 3,
}
