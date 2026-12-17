// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! Inline-to-memory engine enums, auto-generated from NVIDIA Maxwell definitions.

pub mod inline_to_memory_class;
pub mod inline_to_memory_class_state;

/// Notify type.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum NotifyType {
    #[default]
    /// Write only.
    WriteOnly = 0,
    /// Write then awaken.
    WriteThenAwaken = 1,
}

/// Width in GOBs of destination texture.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum SetDstBlockSizeWidth {
    #[default]
    /// One GOB.
    OneGob = 0,
}

/// Height in GOBs of destination texture.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum SetDstBlockSizeHeight {
    #[default]
    /// One GOB.
    OneGob = 0,
    /// Two GOBs.
    TwoGobs = 1,
    /// Four GOBs.
    FourGobs = 2,
    /// Eight GOBs.
    EightGobs = 3,
    /// Sixteen GOBs.
    SixteenGobs = 4,
    /// Thirty-two GOBs.
    ThirtytwoGobs = 5,
}

/// Depth in GOBs of destination texture.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum SetDstBlockSizeDepth {
    #[default]
    /// One GOB.
    OneGob = 0,
    /// Two GOBs.
    TwoGobs = 1,
    /// Four GOBs.
    FourGobs = 2,
    /// Eight GOBs.
    EightGobs = 3,
    /// Sixteen GOBs.
    SixteenGobs = 4,
    /// Thirty-two GOBs.
    ThirtytwoGobs = 5,
}

/// Memory layout of destination texture.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum LaunchDmaDstMemoryLayout {
    #[default]
    /// Block-linear layout.
    Blocklinear = 0,
    /// Pitch-linear layout.
    Pitch = 1,
}

/// DMA completion type.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum LaunchDmaCompletionType {
    #[default]
    /// Disable flushing.
    FlushDisable = 0,
    /// Flush only.
    FlushOnly = 1,
    /// Release semaphore.
    ReleaseSemaphore = 2,
}

/// DMA interrupt type.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum LaunchDmaInterruptType {
    #[default]
    /// No interrupt.
    None = 0,
    /// Fire interrupt.
    Interrupt = 1,
}

/// DMA semaphore structure size.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum LaunchDmaSemaphoreStructSize {
    #[default]
    /// Four words.
    FourWords = 0,
    /// One word.
    OneWord = 1,
}

/// DMA semaphore reduction operation.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum LaunchDmaReductionOp {
    #[default]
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

/// DMA semaphore reduction format.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum LaunchDmaReductionFormat {
    #[default]
    /// Unsigned 32-bit.
    Unsigned32 = 0,
    /// Signed 32-bit.
    Signed32 = 1,
}
