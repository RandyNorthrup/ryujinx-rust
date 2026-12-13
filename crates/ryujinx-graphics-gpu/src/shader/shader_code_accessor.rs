//! Shader code accessor for reading shader bytes from GPU memory.

use crate::memory::MemoryManager;
use crate::shader::hash_table::DataAccessor;

/// Reads shader code from GPU memory through a [`MemoryManager`].
///
/// Pre-fetches shader bytes into an owned buffer so that the [`DataAccessor`]
/// trait can return borrowed slices for hash table lookups.
pub struct ShaderCodeAccessor {
    /// Cached shader code bytes.
    data: Vec<u8>,
}

impl ShaderCodeAccessor {
    /// Creates a new shader code accessor by reading `size` bytes from `base_address`.
    #[must_use]
    pub fn new(memory_manager: &MemoryManager, base_address: u64, size: usize) -> Self {
        let data = memory_manager.get_span_mapped(base_address, size, false);
        Self { data }
    }

    /// Creates a shader code accessor from an already-fetched byte buffer.
    #[must_use]
    pub const fn from_bytes(data: Vec<u8>) -> Self {
        Self { data }
    }

    /// Returns the full underlying byte buffer.
    #[must_use]
    pub fn data(&self) -> &[u8] {
        &self.data
    }
}

impl DataAccessor for ShaderCodeAccessor {
    fn get_span(&self, offset: usize, length: usize) -> &[u8] {
        let end = (offset + length).min(self.data.len());
        if offset >= self.data.len() {
            return &[];
        }
        &self.data[offset..end]
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn from_bytes_accessor() {
        let data = vec![0xDE, 0xAD, 0xBE, 0xEF, 0x01, 0x02, 0x03, 0x04];
        let accessor = ShaderCodeAccessor::from_bytes(data);

        assert_eq!(accessor.get_span(0, 4), &[0xDE, 0xAD, 0xBE, 0xEF]);
        assert_eq!(accessor.get_span(4, 4), &[0x01, 0x02, 0x03, 0x04]);
        assert_eq!(accessor.get_span(2, 3), &[0xBE, 0xEF, 0x01]);
    }

    #[test]
    fn get_span_clamped() {
        let data = vec![1, 2, 3];
        let accessor = ShaderCodeAccessor::from_bytes(data);

        // Requesting more than available returns clamped slice
        assert_eq!(accessor.get_span(0, 100), &[1, 2, 3]);
        // Past end returns empty
        assert_eq!(accessor.get_span(10, 5), &[] as &[u8]);
    }
}
