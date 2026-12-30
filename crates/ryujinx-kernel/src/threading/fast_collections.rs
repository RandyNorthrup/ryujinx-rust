// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! Zero-allocation small inline waiter buffers and fast non-cryptographic
//! integer hashers for kernel synchronization hot paths.

use std::collections::{HashMap, HashSet};
use std::hash::{BuildHasherDefault, Hasher};

/// Golden-ratio 64-bit mixing constant (`floor(2^64 / phi)`).
const FX_HASH_K: u64 = 0x517c_c1b7_2722_0a95;

/// Fast non-cryptographic multiplicative hasher (`FxHash`-style) for trusted
/// internal kernel integer keys (`u64` guest addresses, `ThreadId`).
///
/// Eliminates `SipHash-1-3` overhead on hot mutex, condvar, and address-arbiter
/// tables without adding any external crate dependency.
#[derive(Debug, Default, Clone, Copy)]
pub struct FastIntHasher {
    state: u64,
}

impl FastIntHasher {
    #[inline]
    const fn mix(&mut self, word: u64) {
        self.state = (self.state.rotate_left(5) ^ word).wrapping_mul(FX_HASH_K);
    }
}

impl Hasher for FastIntHasher {
    #[inline]
    fn finish(&self) -> u64 {
        let mut h = self.state;
        h ^= h >> 32;
        h
    }

    #[inline]
    fn write(&mut self, bytes: &[u8]) {
        let mut chunks = bytes.chunks_exact(8);
        for chunk in &mut chunks {
            let mut arr = [0u8; 8];
            arr.copy_from_slice(chunk);
            self.mix(u64::from_ne_bytes(arr));
        }
        let rem = chunks.remainder();
        if !rem.is_empty() {
            let mut tail = 0u64;
            for (i, &b) in rem.iter().enumerate() {
                tail |= u64::from(b) << (i * 8);
            }
            self.mix(tail);
        }
    }

    #[inline]
    fn write_u32(&mut self, i: u32) {
        self.mix(u64::from(i));
    }

    #[inline]
    fn write_u64(&mut self, i: u64) {
        self.mix(i);
    }

    #[inline]
    fn write_usize(&mut self, i: usize) {
        self.mix(i as u64);
    }
}

/// [`std::hash::BuildHasher`] producing [`FastIntHasher`] instances.
pub type FastIntBuildHasher = BuildHasherDefault<FastIntHasher>;

/// [`HashMap`] specialized with [`FastIntBuildHasher`] for internal integer keys.
pub type FastIntMap<K, V> = HashMap<K, V, FastIntBuildHasher>;

/// [`HashSet`] specialized with [`FastIntBuildHasher`] for internal integer keys.
pub type FastIntSet<K> = HashSet<K, FastIntBuildHasher>;

/// Inline waiter capacity before spilling to a heap `Vec`.
pub const INLINE_WAITERS_CAP: usize = 4;

/// MSRV-1.85-safe small inline FIFO waiter buffer (capacity 4 inline + overflow
/// `Vec<T>`). Performs zero heap allocations when `<= 4` waiters are queued.
///
/// Invariant: the logical element order is `inline[..inline_len]` followed by
/// `overflow[..]`. Whenever `overflow` is non-empty, `inline_len == INLINE_WAITERS_CAP`,
/// so `inline_len == 0` guarantees the entire buffer is empty.
#[derive(Debug, Clone)]
pub struct InlineWaiters<T: Copy + Default> {
    inline: [T; INLINE_WAITERS_CAP],
    inline_len: u8,
    overflow: Vec<T>,
}

impl<T: Copy + Default> Default for InlineWaiters<T> {
    fn default() -> Self {
        Self::new()
    }
}

impl<T: Copy + Default> InlineWaiters<T> {
    /// Creates an empty inline waiter buffer with zero heap allocations.
    #[must_use]
    pub fn new() -> Self {
        Self {
            inline: [T::default(); INLINE_WAITERS_CAP],
            inline_len: 0,
            overflow: Vec::new(),
        }
    }

    /// Number of queued waiters.
    #[inline]
    #[must_use]
    pub fn len(&self) -> usize {
        usize::from(self.inline_len) + self.overflow.len()
    }

    /// `true` when zero waiters are queued.
    #[inline]
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.inline_len == 0
    }

    /// Returns the element at `index`.
    ///
    /// # Panics
    ///
    /// Panics if `index >= self.len()`.
    #[inline]
    #[must_use]
    pub fn get(&self, index: usize) -> T {
        let ilen = usize::from(self.inline_len);
        if index < ilen {
            self.inline[index]
        } else {
            self.overflow[index - ilen]
        }
    }

    /// Appends `value` to the back of the queue (zero allocation while `len < 4`).
    #[inline]
    pub fn push(&mut self, value: T) {
        let ilen = usize::from(self.inline_len);
        if ilen < INLINE_WAITERS_CAP {
            self.inline[ilen] = value;
            self.inline_len += 1;
        } else {
            self.overflow.push(value);
        }
    }

    /// Removes and returns the element at `index`, preserving FIFO order of all
    /// remaining elements.
    ///
    /// # Panics
    ///
    /// Panics if `index >= self.len()`.
    pub fn remove(&mut self, index: usize) -> T {
        let ilen = usize::from(self.inline_len);
        if index < ilen {
            let removed = self.inline[index];
            for i in index..(ilen - 1) {
                self.inline[i] = self.inline[i + 1];
            }
            if self.overflow.is_empty() {
                self.inline_len -= 1;
            } else {
                self.inline[ilen - 1] = self.overflow.remove(0);
            }
            removed
        } else {
            self.overflow.remove(index - ilen)
        }
    }

    /// Removes and returns the front element, or `None` if empty.
    #[inline]
    pub fn pop_front(&mut self) -> Option<T> {
        if self.inline_len == 0 {
            None
        } else {
            Some(self.remove(0))
        }
    }

    /// Retains only elements for which `pred` returns `true`, preserving FIFO order.
    pub fn retain(&mut self, mut pred: impl FnMut(&T) -> bool) {
        let ilen = usize::from(self.inline_len);
        let mut write = 0usize;
        for read in 0..ilen {
            let item = self.inline[read];
            if pred(&item) {
                self.inline[write] = item;
                write += 1;
            }
        }
        if !self.overflow.is_empty() {
            self.overflow.retain(&mut pred);
            let refill = (INLINE_WAITERS_CAP - write).min(self.overflow.len());
            if refill > 0 {
                for (slot, item) in self.inline[write..write + refill]
                    .iter_mut()
                    .zip(self.overflow.drain(..refill))
                {
                    *slot = item;
                }
                write += refill;
            }
        }
        #[allow(clippy::cast_possible_truncation)]
        {
            self.inline_len = write as u8;
        }
    }

    /// Iterates over all queued elements in FIFO order.
    pub fn iter(&self) -> impl Iterator<Item = &T> {
        self.inline[..usize::from(self.inline_len)]
            .iter()
            .chain(self.overflow.iter())
    }

    /// Drains all elements in ascending `key` order (preserving FIFO order on
    /// equal keys), performing zero heap allocations when `overflow` is empty.
    pub fn drain_sorted_by_key(
        &mut self,
        mut key: impl FnMut(&T) -> usize,
        mut on_item: impl FnMut(T),
    ) {
        let ilen = usize::from(self.inline_len);
        self.inline_len = 0;
        if self.overflow.is_empty() {
            let mut arr = self.inline;
            // Stable insertion sort on <= 4 inline elements (zero heap allocations).
            for i in 1..ilen {
                let val = arr[i];
                let val_k = key(&val);
                let mut j = i;
                while j > 0 && key(&arr[j - 1]) > val_k {
                    arr[j] = arr[j - 1];
                    j -= 1;
                }
                arr[j] = val;
            }
            for item in arr.into_iter().take(ilen) {
                on_item(item);
            }
            return;
        }
        let mut all = Vec::with_capacity(ilen + self.overflow.len());
        all.extend_from_slice(&self.inline[..ilen]);
        all.append(&mut self.overflow);
        all.sort_by_key(key);
        for item in all {
            on_item(item);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{FastIntMap, INLINE_WAITERS_CAP, InlineWaiters};

    #[test]
    fn inline_waiters_fifo_remove_and_overflow_parity() {
        let mut buf: InlineWaiters<u32> = InlineWaiters::new();
        assert!(buf.is_empty());
        assert_eq!(buf.pop_front(), None);

        // Fill inline capacity with zero overflow allocation.
        for v in 1..=4u32 {
            buf.push(v * 10);
        }
        assert_eq!(buf.len(), INLINE_WAITERS_CAP);
        assert_eq!(buf.overflow.capacity(), 0, "no heap alloc for <= 4 waiters");

        // Spill into overflow.
        for v in 5..=8u32 {
            buf.push(v * 10);
        }
        assert_eq!(buf.len(), 8);
        assert_eq!(buf.get(0), 10);
        assert_eq!(buf.get(3), 40);
        assert_eq!(buf.get(4), 50);
        assert_eq!(buf.get(7), 80);

        // Remove from inline middle pulls overflow[0] into inline[3], keeping FIFO.
        assert_eq!(buf.remove(1), 20);
        assert_eq!(
            buf.iter().copied().collect::<Vec<_>>(),
            vec![10, 30, 40, 50, 60, 70, 80]
        );
        assert_eq!(usize::from(buf.inline_len), INLINE_WAITERS_CAP);

        // Remove from overflow.
        assert_eq!(buf.remove(5), 70);
        assert_eq!(
            buf.iter().copied().collect::<Vec<_>>(),
            vec![10, 30, 40, 50, 60, 80]
        );

        // Retain refills inline from overflow cleanly.
        buf.retain(|&v| v != 10 && v != 40 && v != 60);
        assert_eq!(buf.iter().copied().collect::<Vec<_>>(), vec![30, 50, 80]);
        assert_eq!(buf.overflow, [] as [u32; 0]);
        assert_eq!(buf.inline_len, 3);

        // Pop front drains back to empty.
        assert_eq!(buf.pop_front(), Some(30));
        assert_eq!(buf.pop_front(), Some(50));
        assert_eq!(buf.pop_front(), Some(80));
        assert_eq!(buf.pop_front(), None);
        assert!(buf.is_empty());
    }

    #[test]
    fn inline_waiters_drain_sorted_preserves_fifo_ties_inline_and_overflow() {
        #[derive(Clone, Copy, Default, Debug, PartialEq, Eq)]
        struct Entry {
            tid: u32,
            prio: usize,
        }

        // Inline (<= 4) path.
        let mut inline_buf = InlineWaiters::new();
        inline_buf.push(Entry { tid: 1, prio: 40 });
        inline_buf.push(Entry { tid: 2, prio: 20 });
        inline_buf.push(Entry { tid: 3, prio: 40 });
        inline_buf.push(Entry { tid: 4, prio: 20 });
        let mut out = Vec::new();
        inline_buf.drain_sorted_by_key(|e| e.prio, |e| out.push(e.tid));
        assert_eq!(out, vec![2, 4, 1, 3]);
        assert!(inline_buf.is_empty());

        // Overflow (> 4) path.
        let mut big_buf = InlineWaiters::new();
        for (tid, prio) in [(1, 50), (2, 10), (3, 30), (4, 10), (5, 30), (6, 5)] {
            big_buf.push(Entry { tid, prio });
        }
        let mut out2 = Vec::new();
        big_buf.drain_sorted_by_key(|e| e.prio, |e| out2.push(e.tid));
        assert_eq!(out2, vec![6, 2, 4, 3, 5, 1]);
        assert!(big_buf.is_empty());
    }

    #[test]
    fn fast_int_map_handles_aligned_guest_addresses() {
        let mut map: FastIntMap<u64, u32> = FastIntMap::default();
        for i in 0..256u64 {
            map.insert(0x10_0000_0000 + i * 0x1000, u32::try_from(i).unwrap());
        }
        assert_eq!(map.len(), 256);
        assert_eq!(map.get(&0x10_0005_0000), Some(&0x50));
    }
}
