// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! Buffer migration tracking.
//!
//! When buffers are merged, data from old buffers must remain available for
//! flush-back until the GPU sync where the copy completes. `BufferMigration`
//! holds references to the source ranges so GPU-modified data can still be
//! flushed correctly even after the original buffers are replaced.
//!
//! Corresponds to C# `Ryujinx.Graphics.Gpu.Memory.BufferMigration`.

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicI32, Ordering};

use parking_lot::RwLock;

/// Delegate type for flushing a buffer range.
///
/// `(address, size, sync_number)` -- flush guest memory for the given range,
/// using data valid at the given sync number.
pub type BufferFlushAction = Box<dyn Fn(u64, u64, u64) + Send + Sync>;

/// A record of when buffer data was copied from multiple buffers to one
/// migration target, along with the sync number when the migration will
/// be complete.
///
/// Keeps source buffers alive for data flushes until migration completes.
pub struct BufferMigration {
    /// Source spans for the migration, ordered by increasing base address.
    pub spans: RwLock<Vec<BufferMigrationSpan>>,
    /// Sync number that must be reached for this migration to be removed.
    pub sync_number: u64,
    /// Number of active users traversing this migration's spans.
    ref_count: AtomicI32,
    /// Whether the copy has completed. The source buffers are gone from then on,
    /// so ranges last written before the migration are read from its target too.
    disposed: AtomicBool,
}

impl BufferMigration {
    /// Create a new buffer migration.
    #[must_use]
    pub const fn new(spans: Vec<BufferMigrationSpan>, sync_number: u64) -> Self {
        Self {
            spans: RwLock::new(spans),
            sync_number,
            ref_count: AtomicI32::new(0),
            disposed: AtomicBool::new(false),
        }
    }

    /// Add a span to the migration, preserving ascending base-address order.
    ///
    /// Safe to call after the migration `Arc` has been registered with the GPU
    /// context (for example when multiple source buffers merge into one target
    /// buffer within the same sync window).
    pub fn add_span_to_end(&self, span: BufferMigrationSpan) {
        let mut spans = self.spans.write();
        if spans.last().is_some_and(|last| last.address > span.address) {
            let pos = spans
                .binary_search_by_key(&span.address, |s| s.address)
                .unwrap_or_else(|p| p);
            spans.insert(pos, span);
        } else {
            spans.push(span);
        }
    }

    /// Perform the given range action, or one from a migration that overlaps
    /// and has not synced yet.
    pub fn range_action_with_migration(
        &self,
        offset: u64,
        size: u64,
        sync_number: u64,
        range_action: &dyn Fn(u64, u64, u64),
    ) {
        let sync_diff = sync_number as i64 - self.sync_number as i64;

        // Announce the traversal before checking for disposal, which does the
        // opposite: whichever comes second sees the other.
        self.ref_count.fetch_add(1, Ordering::SeqCst);
        if sync_diff >= 0 || self.disposed.load(Ordering::SeqCst) {
            self.ref_count.fetch_sub(1, Ordering::AcqRel);
            // Migration completed -- use parent action.
            range_action(offset, size, sync_number);
        } else {
            let mut prev_address = offset;
            let end_address = offset + size;

            let spans = self.spans.read();
            for span in spans.iter() {
                if !span.overlaps(offset, size) {
                    continue;
                }

                if span.address > prev_address {
                    // Gap before this span -- flush with parent action.
                    range_action(prev_address, span.address - prev_address, sync_number);
                }

                span.range_action_with_migration(offset, size, sync_number);

                prev_address = span.address + span.size;
            }
            drop(spans);

            if end_address > prev_address {
                // Gap at the end -- flush with parent action.
                range_action(prev_address, end_address - prev_address, sync_number);
            }

            self.ref_count.fetch_sub(1, Ordering::AcqRel);
        }
    }

    /// Dispose the migration once its copy has completed. Spins until all
    /// concurrent traversals finish, then disposes and drops all spans.
    pub fn dispose(&self) {
        self.disposed.store(true, Ordering::SeqCst);
        // Spin until no concurrent traversals.
        while self.ref_count.load(Ordering::SeqCst) > 0 {
            std::hint::spin_loop();
        }

        // The target's range list may hold on to this migration for as long as it
        // lives, which must not keep the source buffers alive.
        let spans = std::mem::take(&mut *self.spans.write());
        for span in &spans {
            span.dispose();
        }
    }
}

/// A record of when buffer data was copied from one buffer to another,
/// for a specific range in a source buffer.
pub struct BufferMigrationSpan {
    /// Offset for the migrated region.
    pub address: u64,
    /// Size of the migrated region.
    pub size: u64,
    /// Action to perform when the migration is no longer needed.
    dispose_action: Box<dyn Fn() + Send + Sync>,
    /// Flush action for the source buffer.
    source_range_action: BufferFlushAction,
    /// Optional chained migration for the source data.
    source: Option<Arc<BufferMigration>>,
}

impl BufferMigrationSpan {
    /// Create a new migration span.
    #[must_use]
    pub fn new(
        address: u64,
        size: u64,
        dispose_action: Box<dyn Fn() + Send + Sync>,
        source_range_action: BufferFlushAction,
        source: Option<Arc<BufferMigration>>,
    ) -> Self {
        Self {
            address,
            size,
            dispose_action,
            source_range_action,
            source,
        }
    }

    /// Check if this span overlaps the given range.
    #[must_use]
    pub const fn overlaps(&self, offset: u64, size: u64) -> bool {
        let end = offset + size;
        let dest_end = self.address + self.size;
        !(end <= self.address || offset >= dest_end)
    }

    /// Perform the source's range action on the given range, clamped to span
    /// bounds. Chains through source migration if present.
    pub fn range_action_with_migration(&self, offset: u64, size: u64, sync_number: u64) {
        let end = (offset + size).min(self.address + self.size);
        let clamped_offset = offset.max(self.address);
        let clamped_size = end - clamped_offset;

        if let Some(source) = &self.source {
            source.range_action_with_migration(
                clamped_offset,
                clamped_size,
                sync_number,
                &*self.source_range_action,
            );
        } else {
            (self.source_range_action)(clamped_offset, clamped_size, sync_number);
        }
    }

    /// Dispose this span, running the dispose action.
    pub fn dispose(&self) {
        (self.dispose_action)();
    }
}

// Safety: BufferMigration uses AtomicI32 for ref_count and all closures are
// Send + Sync.
unsafe impl Send for BufferMigration {}
unsafe impl Sync for BufferMigration {}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::{Arc, Mutex};

    #[test]
    fn span_overlaps_basic() {
        let span = BufferMigrationSpan::new(
            0x1000,
            0x1000,
            Box::new(|| {}),
            Box::new(|_, _, _| {}),
            None,
        );

        assert!(span.overlaps(0x1000, 0x1000));
        assert!(span.overlaps(0x1500, 0x100));
        assert!(span.overlaps(0x0500, 0x1000));
        assert!(!span.overlaps(0x2000, 0x100));
        assert!(!span.overlaps(0x0000, 0x1000));
    }

    #[test]
    fn span_range_action_no_source() {
        let log = Arc::new(Mutex::new(Vec::new()));
        let log2 = log.clone();

        let span = BufferMigrationSpan::new(
            0x1000,
            0x2000,
            Box::new(|| {}),
            Box::new(move |addr, size, sync| {
                log2.lock().unwrap().push((addr, size, sync));
            }),
            None,
        );

        span.range_action_with_migration(0x1000, 0x2000, 42);
        let entries = log.lock().unwrap();
        assert_eq!(entries.len(), 1);
        assert_eq!(entries[0], (0x1000, 0x2000, 42));
    }

    #[test]
    fn span_range_action_clamps() {
        let log = Arc::new(Mutex::new(Vec::new()));
        let log2 = log.clone();

        let span = BufferMigrationSpan::new(
            0x1000,
            0x1000,
            Box::new(|| {}),
            Box::new(move |addr, size, sync| {
                log2.lock().unwrap().push((addr, size, sync));
            }),
            None,
        );

        // Request larger range, should clamp to span bounds.
        span.range_action_with_migration(0x0800, 0x2000, 10);
        let entries = log.lock().unwrap();
        assert_eq!(entries.len(), 1);
        assert_eq!(entries[0], (0x1000, 0x1000, 10));
    }

    #[test]
    fn migration_completed_uses_parent() {
        let log = Arc::new(Mutex::new(Vec::new()));
        let log2 = log.clone();

        let migration = BufferMigration::new(
            vec![BufferMigrationSpan::new(
                0x1000,
                0x1000,
                Box::new(|| {}),
                Box::new(|_, _, _| panic!("should not call source")),
                None,
            )],
            10, // sync_number
        );

        // sync_number 15 >= migration sync 10, so parent action should run.
        migration.range_action_with_migration(0x1000, 0x1000, 15, &move |addr, size, sync| {
            log2.lock().unwrap().push((addr, size, sync));
        });

        let entries = log.lock().unwrap();
        assert_eq!(entries.len(), 1);
        assert_eq!(entries[0], (0x1000, 0x1000, 15));
    }

    #[test]
    fn migration_not_completed_uses_source() {
        let source_log = Arc::new(Mutex::new(Vec::new()));
        let source_log2 = source_log.clone();

        let migration = BufferMigration::new(
            vec![BufferMigrationSpan::new(
                0x1000,
                0x1000,
                Box::new(|| {}),
                Box::new(move |addr, size, sync| {
                    source_log2.lock().unwrap().push((addr, size, sync));
                }),
                None,
            )],
            20, // sync_number -- not yet reached
        );

        let parent_log = Arc::new(Mutex::new(Vec::new()));
        let parent_log2 = parent_log.clone();

        migration.range_action_with_migration(
            0x1000,
            0x1000,
            5, // current sync < 20
            &move |addr, size, sync| {
                parent_log2.lock().unwrap().push((addr, size, sync));
            },
        );

        // Source was called, not parent.
        assert_eq!(source_log.lock().unwrap().len(), 1);
        assert_eq!(parent_log.lock().unwrap().len(), 0);
    }

    #[test]
    fn disposed_migration_reads_older_ranges_from_its_target() {
        let source_alive = Arc::new(());
        let held = Arc::clone(&source_alive);
        let migration = BufferMigration::new(
            vec![BufferMigrationSpan::new(
                0x1000,
                0x1000,
                Box::new(move || {
                    let _ = &held;
                }),
                Box::new(|_, _, _| panic!("the source buffer is deleted")),
                None,
            )],
            20,
        );
        migration.dispose();
        assert_eq!(Arc::strong_count(&source_alive), 1);

        // Written before the migration (sync 5 < 20), but never flushed since.
        let log = Mutex::new(Vec::new());
        migration.range_action_with_migration(0x1000, 0x100, 5, &|addr, size, sync| {
            log.lock().unwrap().push((addr, size, sync));
        });
        assert_eq!(*log.lock().unwrap(), [(0x1000, 0x100, 5)]);
    }

    #[test]
    fn migration_gap_before_span() {
        let source_log = Arc::new(Mutex::new(Vec::new()));
        let source_log2 = source_log.clone();
        let parent_log = Arc::new(Mutex::new(Vec::new()));
        let parent_log2 = parent_log.clone();

        let migration = BufferMigration::new(
            vec![BufferMigrationSpan::new(
                0x2000,
                0x1000,
                Box::new(|| {}),
                Box::new(move |addr, size, sync| {
                    source_log2.lock().unwrap().push((addr, size, sync));
                }),
                None,
            )],
            20,
        );

        migration.range_action_with_migration(
            0x1000,
            0x2000, // 0x1000..0x3000 -- gap at 0x1000..0x2000
            5,
            &move |addr, size, sync| {
                parent_log2.lock().unwrap().push((addr, size, sync));
            },
        );

        let parent_entries = parent_log.lock().unwrap();
        let source_entries = source_log.lock().unwrap();
        // Gap 0x1000..0x2000 handled by parent.
        assert_eq!(parent_entries.len(), 1);
        assert_eq!(parent_entries[0], (0x1000, 0x1000, 5));
        // Span 0x2000..0x3000 handled by source.
        assert_eq!(source_entries.len(), 1);
    }

    #[test]
    fn migration_gap_after_span() {
        let source_log = Arc::new(Mutex::new(Vec::new()));
        let source_log2 = source_log.clone();
        let parent_log = Arc::new(Mutex::new(Vec::new()));
        let parent_log2 = parent_log.clone();

        let migration = BufferMigration::new(
            vec![BufferMigrationSpan::new(
                0x1000,
                0x1000,
                Box::new(|| {}),
                Box::new(move |addr, size, sync| {
                    source_log2.lock().unwrap().push((addr, size, sync));
                }),
                None,
            )],
            20,
        );

        migration.range_action_with_migration(
            0x1000,
            0x2000, // 0x1000..0x3000 -- gap at 0x2000..0x3000
            5,
            &move |addr, size, sync| {
                parent_log2.lock().unwrap().push((addr, size, sync));
            },
        );

        let source_entries = source_log.lock().unwrap();
        let parent_entries = parent_log.lock().unwrap();
        // Span 0x1000..0x2000 handled by source.
        assert_eq!(source_entries.len(), 1);
        // Gap 0x2000..0x3000 handled by parent.
        assert_eq!(parent_entries.len(), 1);
        assert_eq!(parent_entries[0], (0x2000, 0x1000, 5));
    }

    #[test]
    fn dispose_calls_all_span_actions() {
        let disposed = Arc::new(Mutex::new(Vec::new()));
        let d1 = disposed.clone();
        let d2 = disposed.clone();

        let migration = BufferMigration::new(
            vec![
                BufferMigrationSpan::new(
                    0x1000,
                    0x1000,
                    Box::new(move || {
                        d1.lock().unwrap().push(1);
                    }),
                    Box::new(|_, _, _| {}),
                    None,
                ),
                BufferMigrationSpan::new(
                    0x2000,
                    0x1000,
                    Box::new(move || {
                        d2.lock().unwrap().push(2);
                    }),
                    Box::new(|_, _, _| {}),
                    None,
                ),
            ],
            10,
        );

        migration.dispose();
        let entries = disposed.lock().unwrap();
        assert_eq!(entries.len(), 2);
        assert!(entries.contains(&1));
        assert!(entries.contains(&2));
    }

    #[test]
    fn chained_migration() {
        let inner_log = Arc::new(Mutex::new(Vec::new()));
        let inner_log2 = inner_log.clone();

        let inner_migration = BufferMigration::new(
            vec![BufferMigrationSpan::new(
                0x1000,
                0x1000,
                Box::new(|| {}),
                Box::new(move |addr, size, sync| {
                    inner_log2.lock().unwrap().push((addr, size, sync));
                }),
                None,
            )],
            30, // inner not yet complete
        );

        let outer_log = Arc::new(Mutex::new(Vec::new()));
        let outer_log2 = outer_log.clone();

        let outer_migration = BufferMigration::new(
            vec![BufferMigrationSpan::new(
                0x1000,
                0x1000,
                Box::new(|| {}),
                Box::new(move |addr, size, sync| {
                    outer_log2.lock().unwrap().push((addr, size, sync));
                }),
                Some(Arc::new(inner_migration)),
            )],
            20, // outer not yet complete
        );

        let parent_log = Arc::new(Mutex::new(Vec::new()));
        let parent_log2 = parent_log.clone();

        outer_migration.range_action_with_migration(
            0x1000,
            0x1000,
            5, // current sync < both 20 and 30
            &move |addr, size, sync| {
                parent_log2.lock().unwrap().push((addr, size, sync));
            },
        );

        // Should chain: outer → inner source action (since inner sync 30 not reached).
        assert_eq!(inner_log.lock().unwrap().len(), 1);
        assert_eq!(outer_log.lock().unwrap().len(), 0);
        assert_eq!(parent_log.lock().unwrap().len(), 0);
    }
}
