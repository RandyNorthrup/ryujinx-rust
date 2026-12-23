// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! FIFO word -- GPU virtual address + value pair for macro argument queues.

/// A word read from the GPU FIFO, paired with its GPU virtual address.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct FifoWord {
    /// GPU virtual address where the word is located in memory.
    pub gpu_va: u64,
    /// Word value.
    pub word: i32,
}

impl FifoWord {
    /// Creates a new FIFO word.
    #[must_use]
    pub const fn new(gpu_va: u64, word: i32) -> Self {
        Self { gpu_va, word }
    }
}
