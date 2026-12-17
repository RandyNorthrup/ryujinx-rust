// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! Texture operation flags for the IR.

use bitflags::bitflags;

bitflags! {
    /// Flags describing a texture operation.
    #[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
    pub struct TextureFlags: u32 {
        /// No flags.
        const NONE = 0;
        /// Bindless texture access.
        const BINDLESS = 1 << 0;
        /// Gather (texture gather) operation.
        const GATHER = 1 << 1;
        /// Explicit derivatives provided.
        const DERIVATIVES = 1 << 2;
        /// Integer (unnormalized) coordinates.
        const INT_COORDS = 1 << 3;
        /// LOD bias provided.
        const LOD_BIAS = 1 << 4;
        /// Explicit LOD level provided.
        const LOD_LEVEL = 1 << 5;
        /// Single texel offset provided.
        const OFFSET = 1 << 6;
        /// Multiple texel offsets provided (gather).
        const OFFSETS = 1 << 7;
        /// Coherent image access.
        const COHERENT = 1 << 8;

        /// Mask for the atomic operation type (bits 16..19).
        const ATOMIC_MASK = 0xF << 16;

        /// Atomic add.
        const ADD = 0 << 16;
        /// Atomic minimum.
        const MINIMUM = 1 << 16;
        /// Atomic maximum.
        const MAXIMUM = 2 << 16;
        /// Atomic increment.
        const INCREMENT = 3 << 16;
        /// Atomic decrement.
        const DECREMENT = 4 << 16;
        /// Atomic bitwise AND.
        const BITWISE_AND = 5 << 16;
        /// Atomic bitwise OR.
        const BITWISE_OR = 6 << 16;
        /// Atomic bitwise XOR.
        const BITWISE_XOR = 7 << 16;
        /// Atomic swap.
        const SWAP = 8 << 16;
        /// Atomic compare-and-swap.
        const CAS = 9 << 16;
    }
}
