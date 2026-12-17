// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! Syncpoint increment manager.
//!
//! Ensures syncpoint increments happen in strict submission order even
//! when completions arrive out of order.

use std::sync::Arc;

use ryujinx_graphics_device::SynchronizationManager;

struct SyncptIncr {
    id: u32,
    syncpt_id: u32,
    done: bool,
}

/// Manages ordered syncpoint increments.
///
/// All methods are synchronized internally.
pub struct SyncptIncrManager {
    sync_mgr: Arc<dyn SynchronizationManager>,
    incrs: Vec<SyncptIncr>,
    current_id: u32,
}

impl SyncptIncrManager {
    /// Create a new manager backed by `sync_mgr`.
    pub(crate) fn new(sync_mgr: Arc<dyn SynchronizationManager>) -> Self {
        Self {
            sync_mgr,
            incrs: Vec::new(),
            current_id: 0,
        }
    }

    /// Immediate increment -- appends a done entry and flushes.
    pub(crate) fn increment(&mut self, syncpt_id: u32) {
        let id = self.current_id;
        self.current_id = self.current_id.wrapping_add(1);
        self.incrs.push(SyncptIncr {
            id,
            syncpt_id,
            done: true,
        });
        self.increment_all_done();
    }

    /// Deferred increment -- appends a pending entry, returns its handle.
    pub(crate) fn increment_when_done(&mut self, syncpt_id: u32) -> u32 {
        let id = self.current_id;
        self.current_id = self.current_id.wrapping_add(1);
        self.incrs.push(SyncptIncr {
            id,
            syncpt_id,
            done: false,
        });
        id
    }

    /// Mark a deferred increment as done by handle, then flush.
    pub(crate) fn signal_done(&mut self, handle: u32) {
        for incr in &mut self.incrs {
            if incr.id == handle {
                incr.done = true;
                break;
            }
        }
        self.increment_all_done();
    }

    /// Flush all sequential done entries from the front.
    fn increment_all_done(&mut self) {
        while let Some(front) = self.incrs.first() {
            if !front.done {
                break;
            }
            let syncpt_id = front.syncpt_id;
            self.incrs.remove(0);
            self.sync_mgr.increment_syncpoint(syncpt_id);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicU32, Ordering};
    use std::time::Duration;

    struct MockSync {
        values: [AtomicU32; 4],
    }

    impl MockSync {
        fn new() -> Self {
            Self {
                values: std::array::from_fn(|_| AtomicU32::new(0)),
            }
        }
    }

    impl SynchronizationManager for MockSync {
        fn increment_syncpoint(&self, id: u32) -> u32 {
            let idx = id as usize;
            if idx < self.values.len() {
                self.values[idx].fetch_add(1, Ordering::Relaxed) + 1
            } else {
                0
            }
        }
        fn get_syncpoint_value(&self, id: u32) -> u32 {
            let idx = id as usize;
            if idx < self.values.len() {
                self.values[idx].load(Ordering::Relaxed)
            } else {
                0
            }
        }
        fn wait_on_syncpoint(&self, _id: u32, _threshold: u32, _timeout: Duration) -> bool {
            true
        }
    }

    #[test]
    fn immediate_increment() {
        let sync: Arc<dyn SynchronizationManager> = Arc::new(MockSync::new());
        let mut mgr = SyncptIncrManager::new(Arc::clone(&sync));
        mgr.increment(0);
        mgr.increment(0);
        assert_eq!(sync.get_syncpoint_value(0), 2);
    }

    #[test]
    fn deferred_in_order() {
        let sync: Arc<dyn SynchronizationManager> = Arc::new(MockSync::new());
        let mut mgr = SyncptIncrManager::new(Arc::clone(&sync));
        let h0 = mgr.increment_when_done(1);
        let h1 = mgr.increment_when_done(1);
        assert_eq!(sync.get_syncpoint_value(1), 0);

        mgr.signal_done(h0);
        assert_eq!(sync.get_syncpoint_value(1), 1);

        mgr.signal_done(h1);
        assert_eq!(sync.get_syncpoint_value(1), 2);
    }

    #[test]
    fn deferred_out_of_order() {
        let sync: Arc<dyn SynchronizationManager> = Arc::new(MockSync::new());
        let mut mgr = SyncptIncrManager::new(Arc::clone(&sync));
        let h0 = mgr.increment_when_done(2);
        let h1 = mgr.increment_when_done(2);

        // Signal second before first -- should NOT flush until first done.
        mgr.signal_done(h1);
        assert_eq!(sync.get_syncpoint_value(2), 0);

        // Now signal first -- both should flush.
        mgr.signal_done(h0);
        assert_eq!(sync.get_syncpoint_value(2), 2);
    }
}
