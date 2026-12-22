// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

/// GPU engine class ID.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u32)]
pub enum ClassId {
    /// 2D copy engine.
    Twod = 0x902d,
    /// Maxwell 3D graphics engine.
    Threed = 0xb197,
    /// Maxwell compute engine.
    Compute = 0xb1c0,
    /// Inline-to-memory engine.
    InlineToMemory = 0xa140,
    /// Maxwell DMA copy engine.
    Dma = 0xb0b5,
    /// Maxwell GPU FIFO control.
    GpFifo = 0xb06f,
    /// Ampere 3D graphics engine (`AMPERE_B`, Switch 2 / Tegra T239).
    AmpereThreed = 0xc797,
    /// Ampere compute engine (`AMPERE_COMPUTE_B`, Switch 2 / Tegra T239).
    AmpereCompute = 0xc7c0,
    /// Ampere DMA copy engine (`AMPERE_DMA_COPY_B`, Switch 2 / Tegra T239).
    AmpereDma = 0xc7b5,
    /// Ampere GPU FIFO control (`AMPERE_CHANNEL_GPFIFO_B`, Switch 2 / Tegra T239).
    AmpereGpFifo = 0xc76f,
}

impl ClassId {
    /// Returns `true` if a raw `SetObject` class ID (low 16 bits) selects a
    /// Turing/Ampere (`0xC5xx`/`0xC6xx`/`0xC7xx`) engine.
    #[inline]
    #[must_use]
    pub const fn is_ampere_class(raw_class_id: u32) -> bool {
        matches!(
            raw_class_id & 0xFFFF,
            0xc597 | 0xc5c0 | 0xc5b5 | 0xc56f | 0xc697 | 0xc6c0 | 0xc797 | 0xc7c0 | 0xc7b5 | 0xc76f
        )
    }
}
