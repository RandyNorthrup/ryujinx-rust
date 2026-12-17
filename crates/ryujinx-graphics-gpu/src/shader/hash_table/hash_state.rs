// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! FastHash64-based incremental hash state for shader code matching.

/// Incremental hash state using a modified `FastHash64` algorithm.
///
/// Supports additive hashing: call [`continue_hash`](Self::continue_hash) with progressively
/// larger slices of data. Only the new bytes (beyond what was already hashed) are processed.
#[derive(Debug, Clone)]
pub struct HashState {
    hash: u64,
    start: usize,
}

/// `FastHash64` multiplication constant.
const M: u64 = 0x8803_55f2_1e6d_1965;

impl HashState {
    /// Creates a new initialized hash state.
    #[must_use]
    pub const fn new() -> Self {
        Self { hash: 23, start: 0 }
    }

    /// One-shot hash for a complete data slice.
    #[must_use]
    pub fn calc_hash(data: &[u8]) -> u32 {
        let mut state = Self::new();
        state.continue_hash(data);
        state.finalize(data)
    }

    /// Hashes new data beyond what was previously hashed.
    ///
    /// `data` must contain all previously hashed data followed by new data.
    /// Only bytes after the previous end position are hashed.
    pub fn continue_hash(&mut self, data: &[u8]) {
        let mut h = self.hash;
        let remaining = &data[self.start..];

        // Process 8-byte chunks.
        let chunks = remaining.len() / 8;
        for i in 0..chunks {
            let offset = i * 8;
            let value = u64::from_le_bytes([
                remaining[offset],
                remaining[offset + 1],
                remaining[offset + 2],
                remaining[offset + 3],
                remaining[offset + 4],
                remaining[offset + 5],
                remaining[offset + 6],
                remaining[offset + 7],
            ]);
            h ^= mix(value);
            h = h.wrapping_mul(M);
        }

        self.hash = h;
        self.start = data.len() & !7;
    }

    /// Finalizes and returns the hash without modifying internal state.
    ///
    /// `data` must be the full data (starting from the beginning).
    /// Can still call [`continue_hash`](Self::continue_hash) after this.
    #[must_use]
    pub fn finalize(&self, data: &[u8]) -> u32 {
        let mut h = self.hash;

        let remainder = data.len() & 7;
        if remainder != 0 {
            let mut v: u64 = 0;
            let base = data.len() - remainder;
            for i in 0..remainder {
                v |= u64::from(data[base + i]) << (i * 8);
            }
            h ^= mix(v);
            h = h.wrapping_mul(M);
        }

        h = mix(h);
        (h.wrapping_sub(h >> 32)) as u32
    }
}

impl Default for HashState {
    fn default() -> Self {
        Self::new()
    }
}

/// `FastHash64` mix function.
const fn mix(mut h: u64) -> u64 {
    h ^= h >> 23;
    h = h.wrapping_mul(0x2127_599b_f432_5c37);
    h ^= h >> 47;
    h
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn one_shot_hash() {
        let data = b"hello world";
        let h = HashState::calc_hash(data);
        // Deterministic -- same input always same output.
        assert_eq!(h, HashState::calc_hash(data));
    }

    #[test]
    fn incremental_matches_one_shot() {
        let data = b"hello world, this is a longer test string!!";
        let one_shot = HashState::calc_hash(data);

        // Hash in two incremental steps.
        let mut state = HashState::new();
        state.continue_hash(&data[..16]);
        state.continue_hash(data);
        let incremental = state.finalize(data);

        assert_eq!(one_shot, incremental);
    }

    #[test]
    fn empty_data() {
        let h = HashState::calc_hash(b"");
        assert_eq!(h, HashState::calc_hash(b""));
    }

    #[test]
    fn single_byte() {
        let h = HashState::calc_hash(&[42]);
        assert_ne!(h, HashState::calc_hash(&[43]));
    }

    #[test]
    fn exactly_8_bytes() {
        let data = b"12345678";
        let h = HashState::calc_hash(data);
        assert_eq!(h, HashState::calc_hash(data));
    }
}
