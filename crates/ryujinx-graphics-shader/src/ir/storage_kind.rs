// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! Storage kinds for shader I/O and memory operations.

/// Kind of storage accessed by a load/store operation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum StorageKind {
    /// No storage (pure computation).
    None = 0,
    /// Shader input.
    Input = 1,
    /// Shader input (per-patch, tessellation).
    InputPerPatch = 2,
    /// Shader output.
    Output = 3,
    /// Shader output (per-patch, tessellation).
    OutputPerPatch = 4,
    /// Constant buffer.
    ConstantBuffer = 5,
    /// Storage buffer.
    StorageBuffer = 6,
    /// Local (thread-private) memory.
    LocalMemory = 7,
    /// Shared memory (workgroup).
    SharedMemory = 8,
    /// Shared memory, 8-bit access.
    SharedMemory8 = 9,
    /// Shared memory, 16-bit access.
    SharedMemory16 = 10,
    /// Global memory.
    GlobalMemory = 11,
    /// Global memory, signed 8-bit.
    GlobalMemoryS8 = 12,
    /// Global memory, signed 16-bit.
    GlobalMemoryS16 = 13,
    /// Global memory, unsigned 8-bit.
    GlobalMemoryU8 = 14,
    /// Global memory, unsigned 16-bit.
    GlobalMemoryU16 = 15,
    /// Global memory, one 32-bit word of a naturally aligned 64-bit access.
    ///
    /// [`Operation::index`](super::Operation::index) is the number of the word. The
    /// kind promises that the address of word 0 is a multiple of 8, which allows
    /// the words to be accessed at once. The global-to-storage pass replaces it.
    GlobalMemory64 = 16,
    /// Global memory, one 32-bit word of a naturally aligned 128-bit access.
    ///
    /// Like [`Self::GlobalMemory64`], with word 0 at a multiple of 16.
    GlobalMemory128 = 17,
}

impl StorageKind {
    /// Returns `true` if this is an input or output storage kind.
    #[must_use]
    pub const fn is_input_or_output(self) -> bool {
        matches!(
            self,
            Self::Input | Self::InputPerPatch | Self::Output | Self::OutputPerPatch
        )
    }

    /// Returns `true` if this is an output storage kind.
    #[must_use]
    pub const fn is_output(self) -> bool {
        matches!(self, Self::Output | Self::OutputPerPatch)
    }

    /// Returns `true` if this is a per-patch storage kind.
    #[must_use]
    pub const fn is_per_patch(self) -> bool {
        matches!(self, Self::InputPerPatch | Self::OutputPerPatch)
    }
}
