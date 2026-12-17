// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! A minimal guest-memory accessor shared by the video engines (NVDEC, VIC).
//!
//! The video engines read picture-setup / config structs and source surfaces
//! from guest memory and write decoded / composited frames back. This trait is
//! the minimal abstraction over that access, so an engine is independent of the
//! full [`DeviceMemoryManager`](crate::DeviceMemoryManager) and is testable with
//! an in-memory fake. Addresses are full guest byte addresses (the `>> 8`
//! register encoding is already extended by the engine's register file).
//!
//! Writes take `&self`: guest memory is shared, interior-mutable backing.

/// Guest memory as seen by a video engine.
pub trait DeviceMemory {
    /// Reads `buffer.len()` bytes starting at guest `address` into `buffer`.
    /// Reads of unmapped or out-of-range memory fill those bytes with zero.
    fn read(&self, address: u64, buffer: &mut [u8]);

    /// Writes `data` to guest memory starting at `address`. Writes past the end
    /// of mapped memory are clipped.
    fn write(&self, address: u64, data: &[u8]);
}

#[cfg(test)]
mod tests {
    use super::DeviceMemory;
    use std::cell::RefCell;

    /// A flat-buffer fake: address == byte index; reads/writes clip to the buffer.
    struct FlatMemory {
        bytes: RefCell<Vec<u8>>,
    }

    impl DeviceMemory for FlatMemory {
        fn read(&self, address: u64, buffer: &mut [u8]) {
            let bytes = self.bytes.borrow();
            let base = usize::try_from(address).expect("test address fits usize");
            for (i, out) in buffer.iter_mut().enumerate() {
                *out = bytes.get(base + i).copied().unwrap_or(0);
            }
        }

        fn write(&self, address: u64, data: &[u8]) {
            let mut bytes = self.bytes.borrow_mut();
            let base = usize::try_from(address).expect("test address fits usize");
            for (i, &b) in data.iter().enumerate() {
                if let Some(slot) = bytes.get_mut(base + i) {
                    *slot = b;
                }
            }
        }
    }

    #[test]
    fn round_trips_and_clips() {
        let mem = FlatMemory {
            bytes: RefCell::new(vec![0; 0x10]),
        };
        mem.write(0x0E, &[0xAA, 0xBB, 0xCC, 0xDD]); // straddles the end
        let mut buf = [0xFFu8; 4];
        mem.read(0x0E, &mut buf);
        assert_eq!(buf, [0xAA, 0xBB, 0, 0]);
    }
}
