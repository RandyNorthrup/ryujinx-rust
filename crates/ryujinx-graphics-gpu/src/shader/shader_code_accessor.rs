// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! Shader code accessor for reading shader bytes from GPU memory.

use std::borrow::Cow;

use crate::memory::MemoryManager;
use crate::shader::hash_table::DataAccessor;

enum ShaderCodeBacking<'a> {
    /// Zero-copy lazy reader backed directly by guest GPU virtual memory
    /// (mirrors C# `ShaderCodeAccessor`: only reads the exact span requested).
    Live {
        memory_manager: &'a MemoryManager,
        base_address: u64,
    },
    /// Owned byte buffer (used by unit tests and pre-fetched callers).
    Owned(Vec<u8>),
}

/// Reads shader code from GPU memory through a [`MemoryManager`].
pub struct ShaderCodeAccessor<'a> {
    backing: ShaderCodeBacking<'a>,
}

impl<'a> ShaderCodeAccessor<'a> {
    /// Creates a lazy shader code accessor backed by `memory_manager` at
    /// `base_address` without copying guest memory upfront.
    #[must_use]
    pub const fn new_lazy(memory_manager: &'a MemoryManager, base_address: u64) -> Self {
        Self {
            backing: ShaderCodeBacking::Live {
                memory_manager,
                base_address,
            },
        }
    }

    /// Creates a shader code accessor by eagerly reading `size` bytes from `base_address`.
    #[must_use]
    pub fn new(memory_manager: &MemoryManager, base_address: u64, size: usize) -> Self {
        let data = memory_manager.get_span_mapped(base_address, size, false);
        Self {
            backing: ShaderCodeBacking::Owned(data),
        }
    }

    /// Creates a shader code accessor from an already-fetched byte buffer.
    #[must_use]
    pub const fn from_bytes(data: Vec<u8>) -> Self {
        Self {
            backing: ShaderCodeBacking::Owned(data),
        }
    }

    /// Returns the full underlying byte buffer when backed by owned bytes
    /// (empty for lazy GPU-memory accessors).
    #[must_use]
    pub fn data(&self) -> &[u8] {
        match &self.backing {
            ShaderCodeBacking::Owned(data) => data,
            ShaderCodeBacking::Live { .. } => &[],
        }
    }
}

impl DataAccessor for ShaderCodeAccessor<'_> {
    fn get_span(&self, offset: usize, length: usize) -> Cow<'_, [u8]> {
        match &self.backing {
            ShaderCodeBacking::Live {
                memory_manager,
                base_address,
            } => {
                let addr = base_address.wrapping_add(offset as u64);
                Cow::Owned(memory_manager.get_span_mapped(addr, length, false))
            }
            ShaderCodeBacking::Owned(data) => {
                let end = offset.saturating_add(length).min(data.len());
                if offset >= data.len() {
                    Cow::Borrowed(&[])
                } else {
                    Cow::Borrowed(&data[offset..end])
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn from_bytes_accessor() {
        let data = vec![0xDE, 0xAD, 0xBE, 0xEF, 0x01, 0x02, 0x03, 0x04];
        let accessor = ShaderCodeAccessor::from_bytes(data);

        assert_eq!(accessor.get_span(0, 4).as_ref(), &[0xDE, 0xAD, 0xBE, 0xEF]);
        assert_eq!(accessor.get_span(4, 4).as_ref(), &[0x01, 0x02, 0x03, 0x04]);
        assert_eq!(accessor.get_span(2, 3).as_ref(), &[0xBE, 0xEF, 0x01]);
    }

    #[test]
    fn get_span_clamped() {
        let data = vec![1, 2, 3];
        let accessor = ShaderCodeAccessor::from_bytes(data);

        // Requesting more than available returns clamped slice
        assert_eq!(accessor.get_span(0, 100).as_ref(), &[1, 2, 3]);
        // Past end returns empty
        assert_eq!(accessor.get_span(10, 5).as_ref(), &[] as &[u8]);
    }
}
