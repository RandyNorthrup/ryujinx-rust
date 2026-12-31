// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! Thread-safe bitmap using atomic operations.
//!
//! Corresponds to C# `Ryujinx.Memory.Tracking.ConcurrentBitmap`.

use std::sync::atomic::{AtomicBool, AtomicI64, AtomicU64, Ordering};
use std::sync::{Arc, OnceLock};

/// Number of bits per word.
pub const WORD_SIZE: usize = 64;
/// Shift to convert bit index to word index.
pub const WORD_SHIFT: usize = 6;
/// Mask for bit position within a word.
pub const WORD_MASK: usize = WORD_SIZE - 1;

/// Called when a bit of a watched [`ConcurrentBitmap`] is set.
///
/// Runs on the thread that sets it, which may hold the memory tracking lock: it
/// must neither block nor access tracked memory.
pub type BitmapWatcher = Arc<dyn Fn() + Send + Sync>;

/// A bitmap that can be safely modified from multiple threads.
///
/// Each bit is stored in an `AtomicI64` word, using signed integers
/// to match the C# design (which uses `long`).
///
/// Rather than looking at it over and over again, a single watcher can have itself
/// called once a bit is set (see [`Self::watch`]).
pub struct ConcurrentBitmap {
    masks: Vec<AtomicI64>,
    /// L2 summary bitmap: bit `w` is set whenever `masks[w]` may be non-zero
    /// (1 `u64` covers 64 words = 4,096 bits = 16 MiB at 4 KiB granularity).
    summary: Vec<AtomicU64>,
    /// Seqlock state for lock-free summary clearing: high 32 bits hold a
    /// monotonic epoch and low 32 bits count clears currently in flight so
    /// [`Self::summary_word`] never observes a transient `0` dip.
    clear_state: AtomicU64,
    /// Monotonic counter incremented whenever any bit transitions from `0` to
    /// `1`, independent of whether the one-shot watcher is currently armed.
    dirty_gen: AtomicU64,
    watcher: OnceLock<BitmapWatcher>,
    /// Whether to call `watcher` for the next bit that is set.
    armed: AtomicBool,
}

impl ConcurrentBitmap {
    /// Create a new concurrent bitmap with `count` bits.
    ///
    /// If `set` is `true`, all bits are initialized to 1. Those past the last one are
    /// not, as nobody would ever clear them.
    #[must_use]
    pub fn new(count: usize, set: bool) -> Self {
        let num_words = (count + WORD_MASK) / WORD_SIZE;
        let init = if set { -1_i64 } else { 0_i64 };
        let mut masks: Vec<AtomicI64> = (0..num_words).map(|_| AtomicI64::new(init)).collect();
        if let Some(last) = masks.last_mut().filter(|_| count & WORD_MASK != 0) {
            *last.get_mut() &= !(-1 << (count & WORD_MASK));
        }
        let summary_words = num_words.div_ceil(WORD_SIZE);
        let summary: Vec<AtomicU64> = (0..summary_words)
            .map(|sw| {
                let init_sum = if set {
                    let rem = num_words.saturating_sub(sw << WORD_SHIFT);
                    if rem >= WORD_SIZE {
                        u64::MAX
                    } else {
                        (1_u64 << rem) - 1
                    }
                } else {
                    0_u64
                };
                AtomicU64::new(init_sum)
            })
            .collect();
        Self {
            masks,
            summary,
            clear_state: AtomicU64::new(0),
            dirty_gen: AtomicU64::new(0),
            watcher: OnceLock::new(),
            armed: AtomicBool::new(false),
        }
    }

    /// Mask of valid word bits inside summary word `sw`.
    #[inline]
    fn valid_summary_mask(&self, sw: usize) -> u64 {
        let rem = self.masks.len().saturating_sub(sw << WORD_SHIFT);
        if rem >= WORD_SIZE {
            u64::MAX
        } else if rem == 0 {
            0
        } else {
            (1_u64 << rem) - 1
        }
    }

    /// Clears summary bit for `word_index` if `masks[word_index]` is zero,
    /// re-checking with `SeqCst` so a concurrent `set(_, true)` can never lose
    /// its summary bit or watcher notification.
    #[inline]
    fn clear_summary_if_empty(&self, word_index: usize) {
        let sw = word_index >> WORD_SHIFT;
        let sb = 1_u64 << (word_index & WORD_MASK);
        if (self.summary[sw].load(Ordering::Acquire) & sb) == 0 {
            return;
        }
        self.clear_state
            .fetch_add(0x0000_0001_0000_0001, Ordering::SeqCst);
        self.summary[sw].fetch_and(!sb, Ordering::SeqCst);
        if self.masks[word_index].load(Ordering::SeqCst) != 0 {
            self.summary[sw].fetch_or(sb, Ordering::SeqCst);
            if self.armed.load(Ordering::SeqCst) {
                self.notify_watcher();
            }
        }
        self.clear_state.fetch_sub(1, Ordering::SeqCst);
    }

    /// Number of L2 summary words (`word_count().div_ceil(64)`).
    #[inline]
    #[must_use]
    pub fn summary_word_count(&self) -> usize {
        self.summary.len()
    }

    /// Reads L2 summary word `sw` (`Acquire` ordering), where bit `b` is `1`
    /// whenever word `(sw << 6) | b` may be non-zero.
    ///
    /// Never returns a false `0`: if a concurrent summary clear is in progress
    /// on any word, returns all valid word bits for `sw`.
    #[inline]
    #[must_use]
    pub fn summary_word(&self, sw: usize) -> u64 {
        let s0 = self.clear_state.load(Ordering::Acquire);
        let val = self.summary[sw].load(Ordering::Acquire);
        if s0.trailing_zeros() >= 32 && self.clear_state.load(Ordering::Acquire) == s0 {
            return val;
        }
        self.valid_summary_mask(sw)
    }

    #[inline]
    fn summary_word_seq_cst(&self, sw: usize) -> u64 {
        let s0 = self.clear_state.load(Ordering::SeqCst);
        let val = self.summary[sw].load(Ordering::SeqCst);
        if s0.trailing_zeros() >= 32 && self.clear_state.load(Ordering::SeqCst) == s0 {
            return val;
        }
        self.valid_summary_mask(sw)
    }

    /// Set the watcher. It is not called before the first [`Self::watch`].
    ///
    /// There can only be one: later ones are ignored.
    pub fn set_watcher(&self, watcher: BitmapWatcher) {
        let _ = self.watcher.set(watcher);
    }

    /// Have the watcher called, once, as soon as any bit is set.
    ///
    /// Returns `false` if there already is one. The watcher is not going to be
    /// called then, except by a thread that is setting a bit right now.
    #[must_use = "the watcher is not called if a bit is set already"]
    pub fn watch(&self) -> bool {
        // Whoever sets a bit does so before looking at `armed`, and this is the other
        // way around. All of it is sequentially consistent, so at least one of both
        // sees what the other did.
        self.armed.store(true, Ordering::SeqCst);
        for sw in 0..self.summary.len() {
            let mut bits = self.summary_word_seq_cst(sw);
            while bits != 0 {
                let bit = bits.trailing_zeros() as usize;
                bits &= bits - 1;
                let w = (sw << WORD_SHIFT) | bit;
                if self.masks[w].load(Ordering::SeqCst) != 0 {
                    self.armed.store(false, Ordering::SeqCst);
                    return false;
                }
            }
        }
        true
    }

    #[cold]
    fn notify_watcher(&self) {
        // Of several threads setting bits at once, only one gets to do this.
        if self.armed.swap(false, Ordering::SeqCst) {
            if let Some(watcher) = self.watcher.get() {
                watcher();
            }
        }
    }

    /// Number of words in this bitmap.
    #[must_use]
    pub fn word_count(&self) -> usize {
        self.masks.len()
    }

    /// Check if any bit is set.
    #[must_use]
    pub fn any_set(&self) -> bool {
        for sw in 0..self.summary.len() {
            let mut bits = self.summary_word(sw);
            while bits != 0 {
                let bit = bits.trailing_zeros() as usize;
                bits &= bits - 1;
                let w = (sw << WORD_SHIFT) | bit;
                if self.masks[w].load(Ordering::Acquire) != 0 {
                    return true;
                }
            }
        }
        false
    }

    /// Check if a specific bit is set.
    #[must_use]
    pub fn is_set(&self, bit: usize) -> bool {
        let word_index = bit >> WORD_SHIFT;
        let word_bit = bit & WORD_MASK;
        let word_mask = 1_i64 << word_bit;
        (self.masks[word_index].load(Ordering::Acquire) & word_mask) != 0
    }

    /// Check if any bit in the inclusive range `[start, end]` is set.
    #[must_use]
    pub fn is_range_set(&self, start: usize, end: usize) -> bool {
        if start == end {
            return self.is_set(start);
        }

        let start_index = start >> WORD_SHIFT;
        let start_bit = start & WORD_MASK;
        #[allow(clippy::cast_possible_wrap)]
        let start_mask = -1_i64 << start_bit;

        let end_index = end >> WORD_SHIFT;
        let end_bit = end & WORD_MASK;
        #[allow(clippy::cast_possible_wrap)]
        let end_mask = (u64::MAX >> (WORD_MASK - end_bit)) as i64;

        let start_value = self.masks[start_index].load(Ordering::Acquire);

        if start_index == end_index {
            return (start_value & start_mask & end_mask) != 0;
        }

        if (start_value & start_mask) != 0 {
            return true;
        }

        for mask in &self.masks[(start_index + 1)..end_index] {
            if mask.load(Ordering::Acquire) != 0 {
                return true;
            }
        }

        let end_value = self.masks[end_index].load(Ordering::Acquire);
        (end_value & end_mask) != 0
    }

    /// Set or clear a specific bit.
    pub fn set(&self, bit: usize, value: bool) {
        let word_index = bit >> WORD_SHIFT;
        let word_bit = bit & WORD_MASK;
        let word_mask = 1_i64 << word_bit;

        if value {
            let prev = self.masks[word_index].fetch_or(word_mask, Ordering::SeqCst);
            if (prev & word_mask) == 0 {
                self.dirty_gen.fetch_add(1, Ordering::SeqCst);
            }
            let sw = word_index >> WORD_SHIFT;
            let sb = 1_u64 << (word_index & WORD_MASK);
            if (self.summary[sw].load(Ordering::SeqCst) & sb) == 0 {
                self.summary[sw].fetch_or(sb, Ordering::SeqCst);
            }
            if self.armed.load(Ordering::SeqCst) {
                self.notify_watcher();
            }
        } else {
            let prev = self.masks[word_index].fetch_and(!word_mask, Ordering::SeqCst);
            if (prev & !word_mask) == 0 {
                self.clear_summary_if_empty(word_index);
            }
        }
    }

    /// Clear all bits.
    pub fn clear(&self) {
        for (w, mask) in self.masks.iter().enumerate() {
            mask.store(0, Ordering::SeqCst);
            self.clear_summary_if_empty(w);
        }
    }

    /// Read a word at the given index.
    #[must_use]
    pub fn read_word(&self, index: usize) -> i64 {
        self.masks[index].load(Ordering::Acquire)
    }

    /// Monotonic counter incremented whenever any bit transitions `0 -> 1`.
    #[inline]
    #[must_use]
    pub fn dirty_gen(&self) -> u64 {
        self.dirty_gen.load(Ordering::Acquire)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn new_cleared() {
        let bm = ConcurrentBitmap::new(128, false);
        assert!(!bm.any_set());
    }

    #[test]
    fn new_set() {
        let bm = ConcurrentBitmap::new(128, true);
        assert!(bm.any_set());
        assert!(bm.is_set(0));
        assert!(bm.is_set(127));

        // Only those that exist.
        for count in [1, 63, 65, 127] {
            let bm = ConcurrentBitmap::new(count, true);
            for bit in 0..count {
                assert!(bm.is_set(bit));
                bm.set(bit, false);
            }
            assert!(!bm.any_set(), "{count} bits");
        }
    }

    #[test]
    fn set_and_clear_bit() {
        let bm = ConcurrentBitmap::new(128, false);
        bm.set(42, true);
        assert!(bm.is_set(42));
        bm.set(42, false);
        assert!(!bm.is_set(42));
    }

    #[test]
    fn range_check() {
        let bm = ConcurrentBitmap::new(256, false);
        bm.set(100, true);
        assert!(bm.is_range_set(90, 110));
        assert!(!bm.is_range_set(0, 89));
    }

    #[test]
    fn clear_all() {
        let bm = ConcurrentBitmap::new(64, true);
        bm.clear();
        assert!(!bm.any_set());
    }

    #[test]
    fn word_count_matches() {
        assert_eq!(ConcurrentBitmap::new(64, false).word_count(), 1);
        assert_eq!(ConcurrentBitmap::new(65, false).word_count(), 2);
        assert_eq!(ConcurrentBitmap::new(128, false).word_count(), 2);
        assert_eq!(ConcurrentBitmap::new(1, false).word_count(), 1);
    }

    #[test]
    fn read_word() {
        let bm = ConcurrentBitmap::new(64, false);
        assert_eq!(bm.read_word(0), 0);
        bm.set(0, true);
        assert_eq!(bm.read_word(0), 1);
        bm.set(63, true);
        assert_ne!(bm.read_word(0), 1); // Now has bit 0 and 63 set
    }

    /// A bitmap with a watcher that counts how often it is called.
    fn watched(count: usize) -> (Arc<ConcurrentBitmap>, Arc<AtomicI64>) {
        let bm = Arc::new(ConcurrentBitmap::new(count, false));
        let calls = Arc::new(AtomicI64::new(0));
        let counter = Arc::clone(&calls);
        bm.set_watcher(Arc::new(move || {
            counter.fetch_add(1, Ordering::Relaxed);
        }));
        (bm, calls)
    }

    #[test]
    fn watcher_is_called_once_each_time_it_asks_for_it() {
        let (bm, calls) = watched(130);
        let calls = || calls.load(Ordering::Relaxed);
        bm.set(3, true);
        assert_eq!(calls(), 0, "nobody asked");

        // There is a bit already, no matter how many times it is set again.
        assert!(!bm.watch());
        bm.set(3, true);
        bm.set(129, true);
        assert_eq!(calls(), 0);

        bm.set(3, false);
        assert!(!bm.watch(), "looks at all of the words");
        bm.set(129, false);
        assert!(bm.watch());
        assert_eq!(calls(), 0, "clearing does not count");
        bm.set(70, true);
        bm.set(71, true);
        assert_eq!(calls(), 1);

        bm.clear();
        bm.set(70, true);
        assert_eq!(calls(), 1);
    }

    #[test]
    fn no_bit_is_set_without_the_watcher_noticing() {
        const ROUNDS: usize = 20_000;
        let (bm, calls) = watched(128);
        let done = AtomicBool::new(false);
        // One thread sets bits, the other consumes them, but only ever after it was
        // told that there are any. Misses one if it is left waiting in the end.
        std::thread::scope(|scope| {
            scope.spawn(|| {
                for i in 0..ROUNDS {
                    bm.set(i % 128, true);
                    if i % 8 == 0 {
                        std::thread::yield_now();
                    }
                }
                done.store(true, Ordering::Release);
            });
            let mut seen = 0;
            loop {
                let finished = done.load(Ordering::Acquire);
                for bit in 0..128 {
                    bm.set(bit, false);
                }
                if bm.watch() {
                    // Sleeps until called, which has to happen for any further bit.
                    while calls.load(Ordering::Acquire) == seen {
                        if done.load(Ordering::Acquire) {
                            break;
                        }
                        std::hint::spin_loop();
                    }
                    let now = calls.load(Ordering::Acquire);
                    if now == seen {
                        assert!(!bm.any_set(), "set without the watcher being called");
                    }
                    seen = now;
                }
                if finished {
                    break;
                }
            }
        });
    }

    #[test]
    fn range_same_word_check() {
        let bm = ConcurrentBitmap::new(64, false);
        bm.set(5, true);
        assert!(bm.is_range_set(5, 5)); // Single-bit range
        assert!(bm.is_range_set(0, 10)); // Range containing the set bit
        assert!(!bm.is_range_set(6, 63)); // Range not containing it
    }

    #[test]
    fn range_cross_word_boundary() {
        let bm = ConcurrentBitmap::new(256, false);
        bm.set(130, true); // Word 2
        assert!(bm.is_range_set(64, 191)); // Spans words 1..2..3
        assert!(!bm.is_range_set(0, 63)); // Only word 0
    }

    #[test]
    fn concurrent_set_from_multiple_threads() {
        use std::sync::Arc;
        use std::thread;

        let bm = Arc::new(ConcurrentBitmap::new(256, false));
        let mut handles = Vec::new();

        for bit in 0..256_usize {
            let bm_clone = Arc::clone(&bm);
            handles.push(thread::spawn(move || {
                bm_clone.set(bit, true);
            }));
        }
        for handle in handles {
            handle.join().unwrap();
        }

        // All 256 bits should be set.
        for bit in 0..256_usize {
            assert!(bm.is_set(bit), "bit {bit} should be set");
        }
    }

    #[test]
    fn concurrent_set_and_clear() {
        use std::sync::Arc;
        use std::thread;

        let bm = Arc::new(ConcurrentBitmap::new(128, true));
        let mut handles = Vec::new();

        // Even threads clear, odd threads re-set.
        for idx in 0..128_usize {
            let bm_clone = Arc::clone(&bm);
            handles.push(thread::spawn(move || {
                if idx % 2 == 0 {
                    bm_clone.set(idx, false);
                } else {
                    bm_clone.set(idx, true);
                }
            }));
        }
        for handle in handles {
            handle.join().unwrap();
        }

        for idx in 0..128_usize {
            if idx % 2 == 0 {
                assert!(!bm.is_set(idx), "even bit {idx} should be clear");
            } else {
                assert!(bm.is_set(idx), "odd bit {idx} should be set");
            }
        }
    }

    #[test]
    fn summary_tracks_multi_summary_words_and_concurrent_set_clear() {
        let bm = ConcurrentBitmap::new(4200, false);
        assert_eq!(bm.summary_word_count(), 2);
        assert_eq!(bm.summary_word(0), 0);
        assert_eq!(bm.summary_word(1), 0);

        // Set a bit in summary word 1 (word 65 -> bit 4160 + 3 = 4163).
        bm.set(4163, true);
        assert_eq!(bm.summary_word(0), 0);
        assert_eq!(bm.summary_word(1), 1_u64 << 1);
        assert!(bm.any_set());

        // Clear it: summary word 1 returns to 0.
        bm.set(4163, false);
        assert_eq!(bm.summary_word(1), 0);
        assert!(!bm.any_set());

        // Initialized set=true has exact valid summary masks.
        let bm_set = ConcurrentBitmap::new(4200, true);
        assert_eq!(bm_set.summary_word(0), u64::MAX);
        // 4200 bits = 66 words -> word 64 and word 65 in summary word 1 -> 0b11.
        assert_eq!(bm_set.summary_word(1), 0b11);
        bm_set.clear();
        assert_eq!(bm_set.summary_word(0), 0);
        assert_eq!(bm_set.summary_word(1), 0);
        assert!(!bm_set.any_set());

        // Concurrent set/clear stress must never lose a set summary bit.
        let shared = Arc::new(ConcurrentBitmap::new(256, false));
        let done = Arc::new(AtomicBool::new(false));
        let w_bm = Arc::clone(&shared);
        let w_done = Arc::clone(&done);
        let writer = std::thread::spawn(move || {
            for i in 0..20_000_usize {
                let bit = (i & 63) + ((i & 3) * 64);
                w_bm.set(bit, true);
                w_bm.set(bit, false);
            }
            // Leave bit 130 (word 2) permanently set at the end.
            w_bm.set(130, true);
            w_done.store(true, Ordering::Release);
        });
        while !done.load(Ordering::Acquire) {
            let _ = shared.summary_word(0);
            let _ = shared.any_set();
        }
        writer.join().unwrap();
        assert!(shared.is_set(130));
        assert_ne!(shared.summary_word(0) & (1_u64 << 2), 0);
        assert!(shared.any_set());
    }
}
