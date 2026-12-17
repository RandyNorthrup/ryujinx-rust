// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! RAII region for tracked write-back operations.
//!
//! Corresponds to C# `Ryujinx.Memory.WritableRegion`.

use crate::WritableBlock;

/// A region of memory that tracks writes and flushes them on drop.
///
/// When created from a `WritableBlock`, the region copies data into a local
/// buffer. On drop, the modified data is written back to the block.
pub struct WritableRegion {
    block: Option<Box<dyn WritableBlock>>,
    va: u64,
    data: Vec<u8>,
    tracked: bool,
}

impl WritableRegion {
    /// Create a new writable region backed by a local buffer.
    #[must_use]
    pub fn new(block: Box<dyn WritableBlock>, va: u64, data: Vec<u8>, tracked: bool) -> Self {
        Self {
            block: Some(block),
            va,
            data,
            tracked,
        }
    }

    /// Create a writable region without a backing block (no write-back on drop).
    #[must_use]
    pub fn unmanaged(data: Vec<u8>) -> Self {
        Self {
            block: None,
            va: 0,
            data,
            tracked: false,
        }
    }

    /// Get the data as a slice.
    #[must_use]
    pub fn data(&self) -> &[u8] {
        &self.data
    }

    /// Get the data as a mutable slice.
    pub fn data_mut(&mut self) -> &mut [u8] {
        &mut self.data
    }
}

impl Drop for WritableRegion {
    fn drop(&mut self) {
        if let Some(block) = &self.block {
            if self.tracked {
                block.write(self.va, &self.data);
            } else {
                block.write_untracked(self.va, &self.data);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::{Arc, Mutex};

    type WriteLog = Vec<(u64, Vec<u8>)>;

    struct MockBlock {
        written: Arc<Mutex<WriteLog>>,
    }

    impl WritableBlock for MockBlock {
        fn write(&self, va: u64, data: &[u8]) {
            self.written.lock().unwrap().push((va, data.to_vec()));
        }
        fn write_untracked(&self, va: u64, data: &[u8]) {
            self.written.lock().unwrap().push((va, data.to_vec()));
        }
    }

    #[test]
    fn write_back_on_drop() {
        let written = Arc::new(Mutex::new(Vec::new()));
        {
            let block = MockBlock {
                written: Arc::clone(&written),
            };
            let mut region = WritableRegion::new(Box::new(block), 0x1000, vec![0; 4], true);
            region.data_mut()[0] = 0xFF;
        }
        let writes = written.lock().unwrap();
        let len = writes.len();
        let addr = writes[0].0;
        let first_byte = writes[0].1[0];
        drop(writes);
        assert_eq!(len, 1);
        assert_eq!(addr, 0x1000);
        assert_eq!(first_byte, 0xFF);
    }

    #[test]
    fn unmanaged_no_write_back() {
        let region = WritableRegion::unmanaged(vec![1, 2, 3]);
        assert_eq!(region.data(), &[1, 2, 3]);
        // Drop without write-back (no block).
        drop(region);
    }
}
