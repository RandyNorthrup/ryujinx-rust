// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

/// Level of view compatibility between textures.
///
/// Values increase with compatibility (0 = incompatible).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[repr(u8)]
pub enum TextureViewCompatibility {
    /// Completely incompatible.
    Incompatible = 0,
    /// Layout is incompatible.
    LayoutIncompatible = 1,
    /// Can only be used for copy operations.
    CopyOnly = 2,
    /// Format alias (compatible via reinterpretation).
    FormatAlias = 3,
    /// Fully compatible view.
    Full = 4,
}
