// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! The per-process handle table. Mirrors C# `KHandleTable`/`KHandleEntry`.
//!
//! A handle is a 32-bit value encoding `(handle_id << 15) | slot_index`. Slots
//! are recycled through a free list, and each reuse bumps the per-table id
//! counter so a stale handle (old id) cannot alias a new object in the same slot.
//!
//! C# stores `KAutoObject` and reference-counts it by hand; here the table is
//! generic over the stored object (later `Arc<dyn KernelObject>`), so dropping a
//! slot's object on close handles the reference count via `Drop`.
//!
//! Slot indices (< 1024) and ids (< 0x8000) are small, so the integer casts
//! below cannot lose information.
#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::cast_possible_wrap
)]

use ryujinx_horizon_common::{Result as ResultCode, kernel_result};

/// Pseudo-handle referring to the current thread.
pub const SELF_THREAD_HANDLE: i32 = 0x1ffff << 15;
/// Pseudo-handle referring to the current process.
pub const SELF_PROCESS_HANDLE: i32 = (0x1ffff << 15) | 1;

const INDEX_MASK: i32 = 0x7fff;
const DEFAULT_SIZE: u32 = 1024;
const MAX_SIZE: u32 = 1024;

#[derive(Debug, Clone)]
struct Entry<T> {
    obj: Option<T>,
    handle_id: u16,
    next_free: Option<usize>,
}

/// Maps handles to kernel objects of type `T`.
#[derive(Debug, Clone)]
pub struct KHandleTable<T> {
    entries: Vec<Entry<T>>,
    next_free: Option<usize>,
    active_slots: usize,
    size: usize,
    id_counter: u16,
}

impl<T: Clone> KHandleTable<T> {
    /// Creates a handle table of `size` slots (0 means the default 1024).
    ///
    /// # Errors
    ///
    /// Returns [`kernel_result::OUT_OF_MEMORY`] if `size` exceeds the maximum.
    pub fn new(size: u32) -> Result<Self, ResultCode> {
        if size > MAX_SIZE {
            return Err(kernel_result::OUT_OF_MEMORY);
        }
        let size = if size == 0 { DEFAULT_SIZE } else { size } as usize;

        let mut entries = Vec::with_capacity(size);
        for index in 0..size {
            entries.push(Entry {
                obj: None,
                handle_id: 0,
                next_free: if index + 1 < size {
                    Some(index + 1)
                } else {
                    None
                },
            });
        }

        Ok(Self {
            entries,
            next_free: Some(0),
            active_slots: 0,
            size,
            id_counter: 1,
        })
    }

    /// Number of handles currently in use.
    #[must_use]
    pub const fn active_slots(&self) -> usize {
        self.active_slots
    }

    /// Allocates a handle for `obj`.
    ///
    /// # Errors
    ///
    /// Returns [`kernel_result::HANDLE_TABLE_FULL`] when no slots remain.
    pub fn generate_handle(&mut self, obj: T) -> Result<i32, ResultCode> {
        let Some(index) = self.next_free else {
            return Err(kernel_result::HANDLE_TABLE_FULL);
        };
        if self.active_slots >= self.size {
            return Err(kernel_result::HANDLE_TABLE_FULL);
        }

        self.next_free = self.entries[index].next_free;
        self.entries[index].obj = Some(obj);
        self.entries[index].handle_id = self.id_counter;
        self.active_slots += 1;

        let handle = (i32::from(self.id_counter) << 15) | index as i32;
        self.advance_counter();
        Ok(handle)
    }

    /// Returns a clone of the object referred to by `handle`, or `None` if the
    /// handle is invalid or stale.
    #[must_use]
    pub fn get_object(&self, handle: i32) -> Option<T> {
        if handle >> 30 != 0 {
            return None;
        }
        let (index, handle_id) = Self::split(handle);
        if handle_id == 0 || index >= self.size {
            return None;
        }
        let entry = &self.entries[index];
        if i32::from(entry.handle_id) == handle_id {
            return entry.obj.clone();
        }
        None
    }

    /// Closes `handle`, dropping its object. Returns `true` if it was valid.
    pub fn close_handle(&mut self, handle: i32) -> bool {
        if handle >> 30 != 0 || handle == SELF_THREAD_HANDLE || handle == SELF_PROCESS_HANDLE {
            return false;
        }
        let (index, handle_id) = Self::split(handle);
        if handle_id == 0 || index >= self.size {
            return false;
        }

        let entry = &mut self.entries[index];
        if entry.obj.is_some() && i32::from(entry.handle_id) == handle_id {
            entry.obj = None; // drops the object (reference count via Drop)
            entry.next_free = self.next_free;
            self.next_free = Some(index);
            self.active_slots -= 1;
            true
        } else {
            false
        }
    }

    const fn split(handle: i32) -> (usize, i32) {
        let index = (handle & INDEX_MASK) as usize;
        let handle_id = handle >> 15;
        (index, handle_id)
    }

    /// Advances the id counter, wrapping back to 1 before the sign bit is set
    /// (matching the C# `(short)(idCounter + 1) >= 0` test).
    const fn advance_counter(&mut self) {
        let next = self.id_counter.wrapping_add(1);
        self.id_counter = if (next as i16) >= 0 { next } else { 1 };
    }
}

#[cfg(test)]
mod tests {
    use super::KHandleTable;
    use std::sync::Arc;

    #[test]
    fn generate_get_close() {
        let mut table: KHandleTable<Arc<u32>> = KHandleTable::new(4).unwrap();
        let obj = Arc::new(42);
        let handle = table.generate_handle(Arc::clone(&obj)).unwrap();

        assert_eq!(table.active_slots(), 1);
        assert_eq!(*table.get_object(handle).unwrap(), 42);
        // Table holds one reference besides ours.
        assert_eq!(Arc::strong_count(&obj), 2);

        assert!(table.close_handle(handle));
        assert_eq!(table.active_slots(), 0);
        assert!(table.get_object(handle).is_none());
        // Closing dropped the table's reference.
        assert_eq!(Arc::strong_count(&obj), 1);
    }

    #[test]
    fn stale_handle_does_not_alias_reused_slot() {
        let mut table: KHandleTable<Arc<u32>> = KHandleTable::new(1).unwrap();
        let h1 = table.generate_handle(Arc::new(1)).unwrap();
        assert!(table.close_handle(h1));
        // Same slot reused, but a new id -> the old handle is now invalid.
        let h2 = table.generate_handle(Arc::new(2)).unwrap();
        assert_ne!(h1, h2);
        assert!(table.get_object(h1).is_none());
        assert_eq!(*table.get_object(h2).unwrap(), 2);
    }

    #[test]
    fn full_table_errors() {
        let mut table: KHandleTable<Arc<u32>> = KHandleTable::new(2).unwrap();
        assert!(table.generate_handle(Arc::new(1)).is_ok());
        assert!(table.generate_handle(Arc::new(2)).is_ok());
        assert!(table.generate_handle(Arc::new(3)).is_err());
    }

    #[test]
    fn rejects_oversize_and_self_handles() {
        assert!(KHandleTable::<Arc<u32>>::new(2048).is_err());
        let mut table: KHandleTable<Arc<u32>> = KHandleTable::new(4).unwrap();
        assert!(!table.close_handle(super::SELF_THREAD_HANDLE));
        assert!(!table.close_handle(super::SELF_PROCESS_HANDLE));
        assert!(table.get_object(super::SELF_PROCESS_HANDLE).is_none());
    }
}
