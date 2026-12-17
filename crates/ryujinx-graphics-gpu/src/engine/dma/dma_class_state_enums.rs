// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! DMA engine class state enums, auto-generated from NVIDIA Maxwell definitions.

/// Physical memory target.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum SetPhysModeTarget {
    /// Local framebuffer.
    #[default]
    LocalFb = 0,
    /// Coherent system memory.
    CoherentSysmem = 1,
    /// Non-coherent system memory.
    NoncoherentSysmem = 2,
}

/// DMA data transfer type.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum LaunchDmaDataTransferType {
    /// No transfer.
    #[default]
    None = 0,
    /// Pipelined transfer.
    Pipelined = 1,
    /// Non-pipelined transfer.
    NonPipelined = 2,
}

/// DMA semaphore type.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum LaunchDmaSemaphoreType {
    /// No semaphore.
    #[default]
    None = 0,
    /// Release one-word semaphore.
    ReleaseOneWordSemaphore = 1,
    /// Release four-word semaphore.
    ReleaseFourWordSemaphore = 2,
}

/// DMA interrupt type.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum LaunchDmaInterruptType {
    /// No interrupt.
    #[default]
    None = 0,
    /// Blocking interrupt.
    Blocking = 1,
    /// Non-blocking interrupt.
    NonBlocking = 2,
}

/// DMA memory layout.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum LaunchDmaMemoryLayout {
    /// Block-linear layout.
    #[default]
    Blocklinear = 0,
    /// Pitch-linear layout.
    Pitch = 1,
}

/// DMA type (virtual or physical).
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum LaunchDmaType {
    /// Virtual addressing.
    #[default]
    Virtual = 0,
    /// Physical addressing.
    Physical = 1,
}

/// DMA semaphore reduction operation.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u32)]
pub enum LaunchDmaSemaphoreReduction {
    /// Integer minimum.
    #[default]
    Imin = 0,
    /// Integer maximum.
    Imax = 1,
    /// Integer XOR.
    Ixor = 2,
    /// Integer AND.
    Iand = 3,
    /// Integer OR.
    Ior = 4,
    /// Integer add.
    Iadd = 5,
    /// Increment.
    Inc = 6,
    /// Decrement.
    Dec = 7,
    /// Float add.
    Fadd = 10,
}

/// DMA semaphore reduction sign.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum LaunchDmaSemaphoreReductionSign {
    /// Signed.
    #[default]
    Signed = 0,
    /// Unsigned.
    Unsigned = 1,
}

/// DMA L2 bypass mode.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum LaunchDmaBypassL2 {
    /// Use PTE setting.
    #[default]
    UsePteSetting = 0,
    /// Force volatile.
    ForceVolatile = 1,
}

/// Remap component source/destination selection.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum SetRemapComponentsDst {
    /// Source X component.
    #[default]
    SrcX = 0,
    /// Source Y component.
    SrcY = 1,
    /// Source Z component.
    SrcZ = 2,
    /// Source W component.
    SrcW = 3,
    /// Constant A.
    ConstA = 4,
    /// Constant B.
    ConstB = 5,
    /// No write.
    NoWrite = 6,
}

/// Remap component size.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum SetRemapComponentsComponentSize {
    /// One byte.
    #[default]
    One = 0,
    /// Two bytes.
    Two = 1,
    /// Three bytes.
    Three = 2,
    /// Four bytes.
    Four = 3,
}

/// Remap number of components.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum SetRemapComponentsNumComponents {
    /// One component.
    #[default]
    One = 0,
    /// Two components.
    Two = 1,
    /// Three components.
    Three = 2,
    /// Four components.
    Four = 3,
}

/// Block size width in GOBs.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum SetBlockSizeWidth {
    /// One GOB.
    #[default]
    OneGob = 0,
    /// Quarter GOB.
    QuarterGob = 14,
}

/// Block size height in GOBs.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum SetBlockSizeHeight {
    /// One GOB.
    #[default]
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

/// Block size depth in GOBs.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum SetBlockSizeDepth {
    /// One GOB.
    #[default]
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

/// GOB height mode.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum SetBlockSizeGobHeight {
    /// Tesla 4-line GOBs.
    #[default]
    GobHeightTesla4 = 0,
    /// Fermi 8-line GOBs.
    GobHeightFermi8 = 1,
}
