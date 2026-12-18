// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! Relocation and symbol linking types for compiled functions.
//!
//! These types record the locations in emitted machine code that require
//! runtime patching (relocation) after the code has been placed at its
//! final address.

use crate::intermediate_repr::Symbol;

// ---------------------------------------------------------------------------
// RelocEntry
// ---------------------------------------------------------------------------

/// A single relocation entry.
///
/// Records a byte offset into the compiled machine code together with the
/// [`Symbol`] that should be patched at that location.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RelocEntry {
    /// Byte offset from the start of the machine code buffer.
    pub position: u32,
    /// The symbol to patch at [`position`](Self::position).
    pub symbol: Symbol,
}

/// Serialized stride of a [`RelocEntry`] (bytes) for binary format compat.
pub const RELOC_ENTRY_STRIDE: usize = 13;

impl RelocEntry {
    /// Create a new relocation entry.
    #[must_use]
    pub const fn new(position: u32, symbol: Symbol) -> Self {
        Self { position, symbol }
    }
}

impl core::fmt::Display for RelocEntry {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        write!(
            f,
            "(position = {}, symbol = {})",
            self.position, self.symbol
        )
    }
}

impl core::fmt::Display for Symbol {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        write!(f, "{:?}:{}", self.sym_type, self.value)
    }
}

// ---------------------------------------------------------------------------
// RelocInfo
// ---------------------------------------------------------------------------

/// Relocation information for a `CompiledFunction`.
///
/// Wraps a (possibly empty) list of [`RelocEntry`] values.
#[derive(Debug, Clone, Default)]
pub struct RelocInfo {
    entries: Vec<RelocEntry>,
}

impl RelocInfo {
    /// An empty relocation info (no relocations needed).
    pub const EMPTY: Self = Self {
        entries: Vec::new(),
    };

    /// Create from a list of relocation entries.
    #[must_use]
    pub const fn new(entries: Vec<RelocEntry>) -> Self {
        Self { entries }
    }

    /// Borrow the relocation entries.
    #[must_use]
    pub fn entries(&self) -> &[RelocEntry] {
        &self.entries
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::intermediate_repr::SymbolType;

    #[test]
    fn reloc_entry_display() {
        let sym = Symbol::new(SymbolType::DelegateEntry, 42);
        let entry = RelocEntry::new(100, sym);
        let s = format!("{entry}");
        assert!(s.contains("100"));
        assert!(s.contains("42"));
    }

    #[test]
    fn reloc_info_empty() {
        let info = RelocInfo::EMPTY;
        assert!(info.entries().is_empty());
    }

    #[test]
    fn reloc_info_with_entries() {
        let sym = Symbol::new(SymbolType::DelegateEntry, 1);
        let entries = vec![RelocEntry::new(0, sym), RelocEntry::new(8, sym)];
        let info = RelocInfo::new(entries);
        assert_eq!(info.entries().len(), 2);
        assert_eq!(info.entries()[0].position, 0);
        assert_eq!(info.entries()[1].position, 8);
    }
}
