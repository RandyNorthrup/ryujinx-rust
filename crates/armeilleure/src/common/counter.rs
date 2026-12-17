// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! Instrumentation counter backed by an [`EntryTable`].
//!
//! Provides a simple reference-counted counter value that is automatically
//! freed from the backing table when dropped.

use std::sync::Arc;

use super::entry_table::EntryTable;

/// An instrumentation counter backed by an [`EntryTable`].
///
/// Dropping the counter frees its slot in the table.
pub struct Counter<TEntry: Copy + Default> {
    index: usize,
    table: Arc<EntryTable<TEntry>>,
}

impl<TEntry: Copy + Default> Counter<TEntry> {
    /// Allocate a new counter from the given table.
    pub fn new(table: Arc<EntryTable<TEntry>>) -> Self {
        let index = table.allocate();
        Self { index, table }
    }

    /// The index of this counter in the table.
    #[must_use]
    pub const fn index(&self) -> usize {
        self.index
    }

    /// Get the current value.
    #[must_use]
    pub fn value(&self) -> TEntry {
        self.table.get_value(self.index)
    }

    /// Set the value.
    pub fn set_value(&self, value: TEntry) {
        self.table.set_value(self.index, value);
    }

    /// Get a raw pointer to the counter's entry.
    ///
    /// # Safety
    /// The pointer is valid while this `Counter` is alive.
    #[must_use]
    pub unsafe fn as_ptr(&self) -> *mut TEntry {
        unsafe { self.table.get_entry_ptr(self.index) }
    }
}

impl<TEntry: Copy + Default> Drop for Counter<TEntry> {
    fn drop(&mut self) {
        self.table.free(self.index);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn counter_lifecycle() {
        let table = Arc::new(EntryTable::<u64>::new());
        let counter = Counter::new(Arc::clone(&table));
        assert_eq!(counter.value(), 0);
        counter.set_value(5);
        assert_eq!(counter.value(), 5);

        let idx = counter.index();
        drop(counter);

        // After drop, the slot is freed back to the table.
        // Allocating again should reuse the same index.
        let counter2 = Counter::new(Arc::clone(&table));
        assert_eq!(counter2.index(), idx);
        assert_eq!(counter2.value(), 0);
    }
}
