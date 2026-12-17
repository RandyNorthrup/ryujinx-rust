// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! Multi-range writable block -- adapter that writes to a `MultiRange`
//! within a `PhysicalMemory` instance.
//!
//! Corresponds to C# `Ryujinx.Graphics.Gpu.Memory.MultiRangeWritableBlock`.

use std::sync::Arc;

use ryujinx_memory::range::MultiRange;

use super::physical_memory::PhysicalMemory;

/// A writable block targeting a `MultiRange` within physical memory.
///
/// Only supports writes at offset 0 -- the entire data slice is written
/// across the sub-ranges described by the `MultiRange`.
pub struct MultiRangeWritableBlock {
    /// Multi-range describing the target regions.
    range: MultiRange,
    /// Physical memory to write into.
    physical_memory: Arc<PhysicalMemory>,
}

impl MultiRangeWritableBlock {
    /// Create a new writable block for the given multi-range.
    pub const fn new(range: MultiRange, physical_memory: Arc<PhysicalMemory>) -> Self {
        Self {
            range,
            physical_memory,
        }
    }

    /// Write data to the multi-range (tracked).
    ///
    /// # Panics
    ///
    /// Panics if `va` is not zero.
    pub fn write(&self, va: u64, data: &[u8]) {
        assert_eq!(va, 0, "va must be zero for MultiRangeWritableBlock");
        self.physical_memory.write_multi(&self.range, data);
    }

    /// Write data to the multi-range (untracked).
    ///
    /// # Panics
    ///
    /// Panics if `va` is not zero.
    pub fn write_untracked(&self, va: u64, data: &[u8]) {
        assert_eq!(va, 0, "va must be zero for MultiRangeWritableBlock");
        self.physical_memory
            .write_untracked_multi(&self.range, data);
    }
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use crate::memory::buffer::tests_support::MockCpuMemory;

    #[test]
    fn write_at_zero() {
        let cpu_mem = Box::new(MockCpuMemory::new(0x4000));
        let phys = Arc::new(PhysicalMemory::new(cpu_mem));
        let range = MultiRange::single(0x1000, 0x100);
        let block = MultiRangeWritableBlock::new(range, phys.clone());

        block.write(0, &[0xAA; 0x100]);
        let data = phys.get_span(0x1000, 0x100, false);
        assert_eq!(data, vec![0xAA; 0x100]);
    }

    #[test]
    fn write_untracked_at_zero() {
        let cpu_mem = Box::new(MockCpuMemory::new(0x4000));
        let phys = Arc::new(PhysicalMemory::new(cpu_mem));
        let range = MultiRange::single(0x1000, 0x100);
        let block = MultiRangeWritableBlock::new(range, phys.clone());

        block.write_untracked(0, &[0xBB; 0x100]);
        let data = phys.get_span(0x1000, 0x100, false);
        assert_eq!(data, vec![0xBB; 0x100]);
    }

    #[test]
    #[should_panic(expected = "va must be zero")]
    fn write_nonzero_va_panics() {
        let cpu_mem = Box::new(MockCpuMemory::new(0x4000));
        let phys = Arc::new(PhysicalMemory::new(cpu_mem));
        let range = MultiRange::single(0x1000, 0x100);
        let block = MultiRangeWritableBlock::new(range, phys);

        block.write(1, &[0xAA; 0x100]);
    }
}
