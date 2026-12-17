// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

/// GPU engine class ID.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u32)]
pub enum ClassId {
    /// 2D copy engine.
    Twod = 0x902d,
    /// 3D graphics engine.
    Threed = 0xb197,
    /// Compute engine.
    Compute = 0xb1c0,
    /// Inline-to-memory engine.
    InlineToMemory = 0xa140,
    /// DMA copy engine.
    Dma = 0xb0b5,
    /// GPU FIFO control.
    GpFifo = 0xb06f,
}
