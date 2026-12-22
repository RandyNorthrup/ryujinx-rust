// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! Target API and language enums.

// Re-export canonical definitions so existing `use crate::translation::target::*` still works.
pub use crate::enums::{TargetApi, TargetLanguage};

/// Shader translation flags.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct TranslationFlags(u8);

impl TranslationFlags {
    /// No flags.
    pub const NONE: Self = Self(0);
    /// Shader program A (paired vertex).
    pub const VERTEX_A: Self = Self(1 << 0);
    /// Compute shader.
    pub const COMPUTE: Self = Self(1 << 1);
    /// Debug / validation mode.
    pub const DEBUG_MODE: Self = Self(1 << 2);
    /// Ampere SM86/SM87 128-bit ISA (Switch 2 / T239).
    pub const AMPERE: Self = Self(1 << 3);
}

impl TranslationFlags {
    /// Returns `true` if the given flag is set.
    #[must_use]
    pub const fn contains(self, other: Self) -> bool {
        (self.0 & other.0) == other.0
    }

    /// Returns the union of two flag sets.
    #[must_use]
    pub const fn union(self, other: Self) -> Self {
        Self(self.0 | other.0)
    }
}

impl core::ops::BitOr for TranslationFlags {
    type Output = Self;
    fn bitor(self, rhs: Self) -> Self {
        self.union(rhs)
    }
}
