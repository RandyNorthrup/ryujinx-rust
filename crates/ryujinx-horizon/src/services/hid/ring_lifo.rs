// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! The `RingLifo<T>` sample ring the HID shared memory uses for every input
//! state (npad, touchscreen, mouse, keyboard, ...). Port of C#
//! `Hid/Types/SharedMemory/Common/RingLifo<T>` + `AtomicStorage<T>`.
//!
//! A ring is a 32-byte header (`unused`, `buffer_count`, `index`, `count`)
//! followed by [`RING_LIFO_ENTRIES`] entries, each an 8-byte sampling number
//! plus the serialized object. The guest reads `index`/`count` to find the most
//! recent sample. The host writes new samples with [`RingLifo::write`].

use std::sync::atomic::{AtomicU64, Ordering, fence};

/// Source of [`RingLifo::incarnation`]; `0` is never handed out, so a default
/// [`RingRevision`] matches no ring.
static NEXT_INCARNATION: AtomicU64 = AtomicU64::new(1);

/// Identifies the contents a serialized copy of a ring last held: the ring's
/// incarnation and the number of samples written to it by then.
pub type RingRevision = [u64; 2];

/// The number of entries in a ring (`RingLifo<T>.MaxEntries`).
pub const RING_LIFO_ENTRIES: usize = 17;
/// Byte size of a ring's header (`unused` + `buffer_count` + `index` + `count`).
pub const RING_LIFO_HEADER_SIZE: usize = 32;
/// Byte size of an entry's sampling-number prefix (`AtomicStorage.SamplingNumber`).
pub const SAMPLING_NUMBER_SIZE: usize = 8;

/// A fixed-size, sampling-numbered state written into a [`RingLifo`]. Port of the
/// `ISampledDataStruct` contract.
///
/// In `AtomicStorage<T>` the entry is the atomic `SamplingNumber` (8 bytes)
/// followed by the *whole* object `T`, which itself begins with its own
/// `SamplingNumber` field -- so the sampling number appears twice. Accordingly
/// [`Self::write_object`] serializes the **full** object (its leading sampling
/// number included), and [`Self::OBJECT_SIZE`] is the full object size.
pub trait SampledState: Copy + Default {
    /// Byte size of the full serialized object (its leading sampling number
    /// included).
    const OBJECT_SIZE: usize;

    /// This sample's monotonic sampling number (the atomic copy).
    fn sampling_number(&self) -> u64;

    /// Serializes the full object -- its own leading sampling number and all
    /// fields -- into `out`, which is exactly [`Self::OBJECT_SIZE`] bytes.
    fn write_object(&self, out: &mut [u8]);
}

/// A LIFO ring of sampled states, byte-exact with C# `RingLifo<T>`.
#[derive(Debug, Clone)]
pub struct RingLifo<T: SampledState> {
    index: usize,
    count: usize,
    entries: [T; RING_LIFO_ENTRIES],
    /// Unique per created ring: a reset npad gets new rings whose sampling
    /// numbers repeat the old ones'.
    incarnation: u64,
    /// Samples written since creation.
    writes: u64,
}

impl<T: SampledState> Default for RingLifo<T> {
    fn default() -> Self {
        Self::new()
    }
}

impl<T: SampledState> RingLifo<T> {
    /// Creates an empty ring (`buffer_count = MaxEntries`, as `RingLifo.Create`).
    #[must_use]
    pub fn new() -> Self {
        Self {
            index: 0,
            count: 0,
            entries: [T::default(); RING_LIFO_ENTRIES],
            incarnation: NEXT_INCARNATION.fetch_add(1, Ordering::Relaxed),
            writes: 0,
        }
    }

    /// Writes a new sample: advances `index` (mod `MaxEntries`) and increments
    /// `count` (capped at `MaxEntries - 1`). Mirrors `RingLifo<T>.Write`.
    pub const fn write(&mut self, sample: T) {
        let target = (self.index + 1) % RING_LIFO_ENTRIES;
        self.entries[target] = sample;
        self.index = target;
        self.writes += 1;
        if self.count < RING_LIFO_ENTRIES - 1 {
            self.count += 1;
        }
    }

    /// The most recently written sample.
    #[must_use]
    pub const fn latest(&self) -> T {
        self.entries[self.index]
    }

    /// The number of valid samples written (capped at `MaxEntries - 1`).
    #[must_use]
    pub const fn count(&self) -> usize {
        self.count
    }

    /// Byte size of the serialized ring.
    #[must_use]
    pub const fn byte_size() -> usize {
        RING_LIFO_HEADER_SIZE + RING_LIFO_ENTRIES * (SAMPLING_NUMBER_SIZE + T::OBJECT_SIZE)
    }

    /// Serializes the ring (entries first, then header) into the start of `out`,
    /// which must be at least [`Self::byte_size`] bytes.
    ///
    /// Writing entries before publishing the updated `index`/`count` header
    /// (separated by a release fence) ensures a concurrent guest CPU thread
    /// reading live `MAP_SHARED` HID memory via `LDAR` never observes a zeroed
    /// header (`count == 0`) or a partially-written sample.
    pub fn write_into(&self, out: &mut [u8]) {
        for i in 0..RING_LIFO_ENTRIES {
            self.write_entry_into(i, out);
        }

        fence(Ordering::Release);
        let buffer_count = u64::try_from(RING_LIFO_ENTRIES).unwrap_or(0);
        out[0..8].copy_from_slice(&0u64.to_le_bytes()); // unused
        out[8..16].copy_from_slice(&buffer_count.to_le_bytes());
        self.write_position_into(out);
    }

    /// Brings the start of `out`, which held this ring as of `published`, up to
    /// date, rewriting only the samples written since. Those are the slots the
    /// published `index`/`count` still hide from the guest, so unlike a full
    /// [`Self::write_into`] this leaves every sample it can see untouched.
    pub fn publish_into(&self, out: &mut [u8], published: &mut RingRevision) {
        let [incarnation, writes] = *published;
        let pending = usize::try_from(self.writes.wrapping_sub(writes)).unwrap_or(usize::MAX);
        if incarnation != self.incarnation || pending >= RING_LIFO_ENTRIES {
            self.write_into(out);
        } else if pending > 0 {
            for age in (0..pending).rev() {
                let slot = (self.index + RING_LIFO_ENTRIES - age) % RING_LIFO_ENTRIES;
                self.write_entry_into(slot, out);
            }
            fence(Ordering::Release);
            self.write_position_into(out);
        }
        *published = [self.incarnation, self.writes];
    }

    /// Serializes the entry in `slot`, object first, then its atomic sampling
    /// number.
    fn write_entry_into(&self, slot: usize, out: &mut [u8]) {
        let entry = &self.entries[slot];
        let entry_size = SAMPLING_NUMBER_SIZE + T::OBJECT_SIZE;
        let base = RING_LIFO_HEADER_SIZE + slot * entry_size;
        entry.write_object(&mut out[base + 8..base + entry_size]);
        fence(Ordering::Release);
        // The atomic header sampling number is the object's sampling number
        // SHIFTED LEFT BY ONE (C# `ISampledDataStruct.GetSamplingNumber`
        // returns `value << 1` since the SDK20/REV15 support commit); the
        // object then carries its own raw sampling number.
        out[base..base + 8].copy_from_slice(&(entry.sampling_number() << 1).to_le_bytes());
    }

    /// Serializes the header's `index` and `count`.
    fn write_position_into(&self, out: &mut [u8]) {
        out[16..24].copy_from_slice(&u64::try_from(self.index).unwrap_or(0).to_le_bytes());
        out[24..32].copy_from_slice(&u64::try_from(self.count).unwrap_or(0).to_le_bytes());
    }
}

#[cfg(test)]
mod tests {
    use super::{RING_LIFO_ENTRIES, RingLifo, RingRevision, SampledState};

    #[derive(Debug, Clone, Copy, Default, PartialEq)]
    struct Sample {
        sampling_number: u64,
        value: u32,
    }

    impl SampledState for Sample {
        // The full object: its own sampling number (8) + the value (4).
        const OBJECT_SIZE: usize = 12;
        fn sampling_number(&self) -> u64 {
            self.sampling_number
        }
        fn write_object(&self, out: &mut [u8]) {
            out[0..8].copy_from_slice(&self.sampling_number.to_le_bytes());
            out[8..12].copy_from_slice(&self.value.to_le_bytes());
        }
    }

    #[test]
    fn write_advances_index_and_caps_count() {
        let mut ring = RingLifo::<Sample>::new();
        assert_eq!(ring.count(), 0);
        for i in 1..=3u64 {
            ring.write(Sample {
                sampling_number: i,
                value: u32::try_from(i).unwrap() * 10,
            });
        }
        assert_eq!(ring.count(), 3);
        assert_eq!(
            ring.latest(),
            Sample {
                sampling_number: 3,
                value: 30
            }
        );

        // Writing past capacity wraps the index and caps count at MaxEntries-1.
        for i in 4..=40u64 {
            ring.write(Sample {
                sampling_number: i,
                value: u32::try_from(i).unwrap(),
            });
        }
        assert_eq!(ring.count(), RING_LIFO_ENTRIES - 1);
        assert_eq!(ring.latest().sampling_number, 40);
    }

    #[test]
    fn publishing_increments_matches_a_full_serialization() {
        let sample = |i: u64| Sample {
            sampling_number: i,
            value: u32::try_from(i).unwrap() * 3,
        };
        let full = |ring: &RingLifo<Sample>| {
            let mut bytes = vec![0u8; RingLifo::<Sample>::byte_size()];
            ring.write_into(&mut bytes);
            bytes
        };
        let mut ring = RingLifo::<Sample>::new();
        let mut live = vec![0xEEu8; RingLifo::<Sample>::byte_size()];
        let mut revision = RingRevision::default();
        let mut next = 1u64;
        // Bursts below, at, and beyond the ring's capacity, wrapping repeatedly.
        for burst in [0usize, 1, 3, 1, 16, 17, 40, 0, 2] {
            for _ in 0..burst {
                ring.write(sample(next));
                next += 1;
            }
            ring.publish_into(&mut live, &mut revision);
            assert_eq!(live, full(&ring), "burst of {burst}");
        }

        // A recreated ring restarts its sampling numbers and write count, which
        // must not be mistaken for the old ring's.
        ring = RingLifo::new();
        for i in 1..next {
            ring.write(sample(i + 1000));
        }
        ring.publish_into(&mut live, &mut revision);
        assert_eq!(live, full(&ring));
    }

    #[test]
    fn serializes_header_and_entries() {
        let mut ring = RingLifo::<Sample>::new();
        ring.write(Sample {
            sampling_number: 7,
            value: 0xABCD,
        });

        let mut bytes = vec![0u8; RingLifo::<Sample>::byte_size()];
        ring.write_into(&mut bytes);

        // Header: unused=0, buffer_count=17, index=1, count=1.
        assert_eq!(u64::from_le_bytes(bytes[8..16].try_into().unwrap()), 17);
        assert_eq!(u64::from_le_bytes(bytes[16..24].try_into().unwrap()), 1);
        assert_eq!(u64::from_le_bytes(bytes[24..32].try_into().unwrap()), 1);
        // Entry 1 (the write target): the atomic sampling number (the object's
        // sampling number << 1, per C# `ISampledDataStruct.GetSamplingNumber`),
        // then the object (its own raw sampling number, then the value). Entry
        // stride = 8 + 12 = 20.
        let base = 32 + 20;
        assert_eq!(
            u64::from_le_bytes(bytes[base..base + 8].try_into().unwrap()),
            14
        ); // atomic = 7 << 1
        assert_eq!(
            u64::from_le_bytes(bytes[base + 8..base + 16].try_into().unwrap()),
            7
        ); // object's
        assert_eq!(
            u32::from_le_bytes(bytes[base + 16..base + 20].try_into().unwrap()),
            0xABCD
        );
    }
}
