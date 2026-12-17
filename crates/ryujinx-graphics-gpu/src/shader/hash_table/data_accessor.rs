// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! Data accessor trait for hash table lookups.

use std::borrow::Cow;

/// Data accessor for reading chunks of unknown-length data during hash table lookups.
///
/// Used by the partitioned hash table to access data and find matches.
/// The data size is assumed unknown, so the hash table guesses sizes
/// based on existing entries.
pub trait DataAccessor {
    /// Gets a span of data at the specified offset, with at most the specified length.
    ///
    /// May return fewer than `length` bytes if no more data is available.
    fn get_span(&self, offset: usize, length: usize) -> Cow<'_, [u8]>;
}
