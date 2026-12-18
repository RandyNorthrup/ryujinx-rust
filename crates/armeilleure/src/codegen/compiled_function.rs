// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! The output of a code generation pass.

use super::linking::RelocInfo;
use super::unwinding::UnwindInfo;

/// A compiled function ready to be mapped into executable memory.
///
/// Holds the raw machine code bytes together with relocation and
/// unwinding metadata.
#[derive(Debug, Clone)]
pub struct CompiledFunction {
    /// The emitted machine code.
    code: Vec<u8>,
    /// Stack unwinding metadata.
    unwind_info: UnwindInfo,
    /// Relocation metadata.
    reloc_info: RelocInfo,
}

impl CompiledFunction {
    /// Create a new compiled function.
    #[must_use]
    pub const fn new(code: Vec<u8>, unwind_info: UnwindInfo, reloc_info: RelocInfo) -> Self {
        Self {
            code,
            unwind_info,
            reloc_info,
        }
    }

    /// The raw machine code bytes.
    #[must_use]
    pub fn code(&self) -> &[u8] {
        &self.code
    }

    /// The unwinding information.
    #[must_use]
    pub const fn unwind_info(&self) -> &UnwindInfo {
        &self.unwind_info
    }

    /// The relocation information.
    #[must_use]
    pub const fn reloc_info(&self) -> &RelocInfo {
        &self.reloc_info
    }

    /// Consume and return the raw code bytes.
    #[must_use]
    pub fn into_code(self) -> Vec<u8> {
        self.code
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn compiled_function_accessors() {
        let code = vec![0xCC, 0x90, 0xC3];
        let cf = CompiledFunction::new(code.clone(), UnwindInfo::default(), RelocInfo::EMPTY);
        assert_eq!(cf.code(), &code[..]);
        assert_eq!(cf.unwind_info().push_entries, []);
        assert!(cf.reloc_info().entries().is_empty());
    }

    #[test]
    fn compiled_function_into_code() {
        let code = vec![0x48, 0x89, 0xE5];
        let cf = CompiledFunction::new(code.clone(), UnwindInfo::default(), RelocInfo::EMPTY);
        assert_eq!(cf.into_code(), code);
    }
}
