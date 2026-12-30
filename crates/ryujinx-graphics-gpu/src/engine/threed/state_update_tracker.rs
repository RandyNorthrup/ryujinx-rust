// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! GPU state update tracker.
//!
//! Maps register byte offsets to callback groups and tracks which groups
//! are dirty (need updating) via a 64-bit bitmask. Used by the 3D engine
//! to batch state updates -- only groups whose registers were written
//! since the last draw call get their update callbacks invoked.

/// Maximum number of u32 registers tracked.
pub(crate) const BLOCK_SIZE: usize = 0xE00;

/// Size of each register in bytes.
const REGISTER_SIZE: usize = std::mem::size_of::<u32>();

/// A byte-offset range within a state struct that maps to a callback group.
#[derive(Debug, Clone, Copy)]
pub struct FieldRange {
    /// Start byte offset of the field within the state struct.
    pub offset: usize,
    /// Size of the field in bytes (rounded up to 4-byte alignment internally).
    pub size: usize,
}

/// GPU state update tracker.
///
/// When a register write occurs, [`set_dirty`](Self::set_dirty) marks the
/// associated group as dirty. On [`update`](Self::update), all dirty groups
/// matching a check mask are dispatched to the caller for processing.
///
/// Supports up to 64 callback groups (one bit per group in the dirty mask).
pub struct StateUpdateTracker {
    /// Maps register index (offset / 4) to group index + 1. Zero means unmapped.
    register_to_group: Box<[u8; BLOCK_SIZE]>,
    /// Number of callback groups.
    num_groups: usize,
    /// Bitmask of dirty groups.
    dirty_mask: u64,
}

impl StateUpdateTracker {
    /// Creates a new state update tracker.
    ///
    /// `group_fields` is a slice where each element is the set of [`FieldRange`]s
    /// for that callback group. Group indices are assigned in order (0, 1, 2, ...).
    ///
    /// # Panics
    ///
    /// Panics if more than 64 groups are specified.
    #[must_use]
    pub fn new(group_fields: &[&[FieldRange]]) -> Self {
        assert!(
            group_fields.len() <= 64,
            "StateUpdateTracker supports at most 64 groups"
        );

        let mut mapping = Box::new([0u8; BLOCK_SIZE]);

        for (group_index, fields) in group_fields.iter().enumerate() {
            let encoded = (group_index + 1) as u8;

            for field in *fields {
                let aligned_size = (field.size + 3) & !3;
                let start_reg = field.offset / REGISTER_SIZE;
                let end_reg = (field.offset + aligned_size) / REGISTER_SIZE;

                for reg in start_reg..end_reg {
                    if reg < BLOCK_SIZE {
                        mapping[reg] = encoded;
                    }
                }
            }
        }

        Self {
            register_to_group: mapping,
            num_groups: group_fields.len(),
            dirty_mask: 0,
        }
    }

    /// Direct pointers to the register-to-group table (length [`BLOCK_SIZE`])
    /// and the dirty bitmask, for native MME JIT register windows.
    #[inline]
    #[must_use]
    pub(crate) fn window_pointers(&mut self) -> (*const u8, *mut u64) {
        (self.register_to_group.as_ptr(), &raw mut self.dirty_mask)
    }

    /// Marks the group associated with the register at `offset` (in bytes) as dirty.
    #[inline]
    pub fn set_dirty(&mut self, offset: i32) {
        let index = offset as u32 as usize / REGISTER_SIZE;

        if index < BLOCK_SIZE {
            let group_index = self.register_to_group[index];
            self.dirty_mask |= u64::from(group_index != 0) << (group_index.wrapping_sub(1) & 63);
        }
    }

    /// Forces a specific group as dirty by index.
    ///
    /// # Panics
    ///
    /// Panics if `group_index` is out of range.
    pub fn force_dirty(&mut self, group_index: usize) {
        assert!(
            group_index < self.num_groups,
            "group_index {group_index} out of range ({})",
            self.num_groups
        );
        self.dirty_mask |= 1u64 << group_index;
    }

    /// Forces all groups as dirty.
    pub const fn set_all_dirty(&mut self) {
        self.dirty_mask = u64::MAX >> (64 - self.num_groups);
    }

    /// Returns whether the given group is dirty.
    #[must_use]
    pub const fn is_dirty(&self, group_index: usize) -> bool {
        (self.dirty_mask & (1u64 << group_index)) != 0
    }

    /// Processes all dirty groups matching `check_mask`, calling `dispatch`
    /// for each dirty group index, then clears those groups from the dirty mask.
    #[inline]
    pub fn update<F: FnMut(usize)>(&mut self, check_mask: u64, mut dispatch: F) {
        let mut mask = self.dirty_mask & check_mask;
        if mask == 0 {
            return;
        }

        while mask != 0 {
            let group_index = mask.trailing_zeros() as usize;
            dispatch(group_index);
            mask &= !(1u64 << group_index);
        }

        self.dirty_mask &= !check_mask;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn set_dirty_maps_offset_to_group() {
        // Group 0 covers offset 0x100..0x108 (2 registers)
        // Group 1 covers offset 0x200..0x204 (1 register)
        let tracker = StateUpdateTracker::new(&[
            &[FieldRange {
                offset: 0x100,
                size: 8,
            }],
            &[FieldRange {
                offset: 0x200,
                size: 4,
            }],
        ]);
        assert!(!tracker.is_dirty(0));
        assert!(!tracker.is_dirty(1));

        let mut tracker = tracker;
        tracker.set_dirty(0x100);
        assert!(tracker.is_dirty(0));
        assert!(!tracker.is_dirty(1));

        tracker.set_dirty(0x200);
        assert!(tracker.is_dirty(1));
    }

    #[test]
    fn update_dispatches_and_clears() {
        let mut tracker = StateUpdateTracker::new(&[
            &[FieldRange { offset: 0, size: 4 }],
            &[FieldRange { offset: 4, size: 4 }],
            &[FieldRange { offset: 8, size: 4 }],
        ]);

        tracker.set_dirty(0);
        tracker.set_dirty(8);

        let mut dispatched = Vec::new();
        tracker.update(u64::MAX, |g| dispatched.push(g));

        assert_eq!(dispatched, vec![0, 2]);
        assert!(!tracker.is_dirty(0));
        assert!(!tracker.is_dirty(2));
    }

    #[test]
    fn update_respects_check_mask() {
        let mut tracker = StateUpdateTracker::new(&[
            &[FieldRange { offset: 0, size: 4 }],
            &[FieldRange { offset: 4, size: 4 }],
        ]);

        tracker.set_all_dirty();

        let mut dispatched = Vec::new();
        // Only check group 1 (bit 1)
        tracker.update(0b10, |g| dispatched.push(g));

        assert_eq!(dispatched, vec![1]);
        // Group 0 still dirty
        assert!(tracker.is_dirty(0));
        assert!(!tracker.is_dirty(1));
    }

    #[test]
    fn force_dirty_sets_bit() {
        let mut tracker = StateUpdateTracker::new(&[
            &[FieldRange { offset: 0, size: 4 }],
            &[FieldRange { offset: 4, size: 4 }],
        ]);

        tracker.force_dirty(1);
        assert!(!tracker.is_dirty(0));
        assert!(tracker.is_dirty(1));
    }

    #[test]
    fn set_all_dirty_sets_all_groups() {
        let mut tracker = StateUpdateTracker::new(&[
            &[FieldRange { offset: 0, size: 4 }],
            &[FieldRange { offset: 4, size: 4 }],
            &[FieldRange { offset: 8, size: 4 }],
        ]);

        tracker.set_all_dirty();
        assert!(tracker.is_dirty(0));
        assert!(tracker.is_dirty(1));
        assert!(tracker.is_dirty(2));
    }

    #[test]
    fn unmapped_offset_does_not_dirty() {
        let mut tracker = StateUpdateTracker::new(&[&[FieldRange {
            offset: 0x100,
            size: 4,
        }]]);

        tracker.set_dirty(0);
        assert!(!tracker.is_dirty(0));
    }
}
