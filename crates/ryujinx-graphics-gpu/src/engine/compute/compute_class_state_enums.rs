// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! Compute engine class state enums, auto-generated from NVIDIA Maxwell definitions.

/// Notify type.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum NotifyType {
    /// Write only.
    WriteOnly = 0,
    /// Write then awaken.
    WriteThenAwaken = 1,
}

/// CWD control SM selection mode.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum SetCwdControlSmSelection {
    /// Load-balanced selection.
    LoadBalanced = 0,
    /// Round-robin selection.
    RoundRobin = 1,
}

/// Cache line invalidation scope.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum InvalidateCacheLines {
    /// All cache lines.
    All = 0,
    /// One cache line.
    One = 1,
}

/// GWC SCG type.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum SetGwcScgTypeScgType {
    /// Graphics compute 0.
    GraphicsCompute0 = 0,
    /// Compute 1.
    Compute1 = 1,
}

/// Render enable override mode.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum SetRenderEnableOverrideMode {
    /// Use render enable.
    UseRenderEnable = 0,
    /// Always render.
    AlwaysRender = 1,
    /// Never render.
    NeverRender = 2,
}

/// Report semaphore D operation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum SetReportSemaphoreDOperation {
    /// Release.
    Release = 0,
    /// Trap.
    Trap = 3,
}

/// Report semaphore D structure size.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum SetReportSemaphoreDStructureSize {
    /// Four words.
    FourWords = 0,
    /// One word.
    OneWord = 1,
}

/// Report semaphore D reduction operation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum SetReportSemaphoreDReductionOp {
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

/// Report semaphore D reduction format.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum SetReportSemaphoreDReductionFormat {
    /// Unsigned 32-bit.
    Unsigned32 = 0,
    /// Signed 32-bit.
    Signed32 = 1,
}
