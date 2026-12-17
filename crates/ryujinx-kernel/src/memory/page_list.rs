// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! A list of physical page ranges. Mirrors C# `KPageList`/`KPageNode`.
//!
//! Allocations from a [`super::region_manager::KMemoryRegionManager`] return a
//! `KPageList`: a set of (address, page-count) runs that together hold the
//! requested number of pages but need not be physically contiguous.

use super::PAGE_SIZE;

/// A contiguous run of physical pages.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct KPageNode {
    /// Physical start address.
    pub address: u64,
    /// Number of pages.
    pub pages_count: u64,
}

/// An ordered list of physical page runs.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct KPageList {
    nodes: Vec<KPageNode>,
}

impl KPageList {
    /// Creates an empty list.
    #[must_use]
    pub const fn new() -> Self {
        Self { nodes: Vec::new() }
    }

    /// The page runs, in insertion order.
    #[must_use]
    pub fn nodes(&self) -> &[KPageNode] {
        &self.nodes
    }

    /// `true` if the list holds no pages.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.nodes.is_empty()
    }

    /// Appends a run, coalescing with the previous one if physically adjacent.
    pub fn add_range(&mut self, address: u64, pages_count: u64) {
        if pages_count == 0 {
            return;
        }
        if let Some(last) = self.nodes.last_mut() {
            if last.address + last.pages_count * PAGE_SIZE == address {
                last.pages_count += pages_count;
                return;
            }
        }
        self.nodes.push(KPageNode {
            address,
            pages_count,
        });
    }

    /// Total number of pages across all runs.
    #[must_use]
    pub fn pages_count(&self) -> u64 {
        self.nodes.iter().map(|n| n.pages_count).sum()
    }
}

#[cfg(test)]
mod tests {
    use super::{KPageList, PAGE_SIZE};

    #[test]
    fn coalesces_adjacent_runs() {
        let mut list = KPageList::new();
        list.add_range(0x1000, 2); // [0x1000, 0x3000)
        list.add_range(0x3000, 3); // adjacent -> coalesce
        list.add_range(0x9000, 1); // gap -> separate
        assert_eq!(list.nodes().len(), 2);
        assert_eq!(list.nodes()[0].address, 0x1000);
        assert_eq!(list.nodes()[0].pages_count, 5);
        assert_eq!(list.nodes()[1].address, 0x9000);
        assert_eq!(list.pages_count(), 6);
        assert_eq!(PAGE_SIZE, 0x1000);
    }
}
