// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! Host1x engine class -- handles syncpoint waits.

use std::sync::Arc;
use std::time::Duration;

use ryujinx_graphics_device::{DeviceState, RwCallback, SynchronizationManager};

/// Register layout for the Host1x class.
///
/// Only the fields actively used by the implementation are named;
/// the rest are reserved padding.
#[repr(C)]
#[derive(Default, Clone, Copy)]
struct Host1xClassRegisters {
    incr_syncpt: i32,
    incr_syncpt_cntrl: i32,
    incr_syncpt_error: i32,
    _reserved_0c: [i32; 5],
    wait_syncpt: i32,
    wait_syncpt_base: i32,
    wait_syncpt_incr: i32,
    load_syncpt_base: i32,
    incr_syncpt_base: i32,
    clear: i32,
    wait: i32,
    wait_with_intr: i32,
    delay_usec: i32,
    tickcount_hi: i32,
    tickcount_lo: i32,
    tickctrl: i32,
    _reserved_50: [i32; 23],
    indctrl: i32,
    indoff2: i32,
    indoff: i32,
    _inddata: [i32; 31],
    load_syncpt_payload32: i32,
    stallctrl: i32,
    wait_syncpt32: i32,
    wait_syncpt_base32: i32,
    load_syncpt_base32: i32,
    incr_syncpt_base32: i32,
    stallcount_hi: i32,
    stallcount_lo: i32,
    xrefctrl: i32,
    channel_xref_hi: i32,
    channel_xref_lo: i32,
}

/// Number of hardware syncpoints, which the 8-bit ids of `WaitSyncpt32` exceed.
const MAX_HARDWARE_SYNCPOINTS: u32 = 192;

/// Byte offset of `load_syncpt_payload32` within the register struct.
const LOAD_SYNCPT_PAYLOAD32_OFFSET: usize = 0x100;
/// Byte offset of `wait_syncpt32` within the register struct.
const WAIT_SYNCPT32_OFFSET: usize = 0x108;

/// The Host1x synchronization engine class.
///
/// Handles `WaitSyncpt32` by extracting the syncpoint ID and waiting
/// on the threshold loaded into `LoadSyncptPayload32`.
pub struct Host1xClass {
    sync_mgr: Arc<dyn SynchronizationManager>,
    state: DeviceState<Host1xClassRegisters>,
}

impl Host1xClass {
    /// Create a new Host1x class backed by `sync_mgr`.
    pub fn new(sync_mgr: Arc<dyn SynchronizationManager>) -> Self {
        let mut state = DeviceState::new();
        // Register WaitSyncpt32 write callback.
        state.register_callback(
            WAIT_SYNCPT32_OFFSET,
            RwCallback::write_only(|_| {
                // Actual wait logic is handled in `process_wait_syncpt32`
                // which is called explicitly after write.
            }),
        );
        Self { sync_mgr, state }
    }

    /// Read a register at byte `offset`.
    #[must_use]
    pub fn read(&self, offset: i32) -> i32 {
        self.state.read(offset)
    }

    /// Write to a register at byte `offset`.
    pub fn write(&mut self, offset: i32, data: i32) {
        self.state.write(offset, data);
        // Check if this was a WaitSyncpt32 write.
        if offset as usize == WAIT_SYNCPT32_OFFSET {
            self.process_wait_syncpt32(data);
        }
    }

    /// Process `WaitSyncpt32`: extract syncpt ID from low 8 bits of data,
    /// read threshold from `LoadSyncptPayload32`, wait indefinitely.
    ///
    /// Waiting for a syncpoint that does not exist would never end, so it is skipped.
    fn process_wait_syncpt32(&self, data: i32) {
        let syncpt_id = (data & 0xFF) as u32;
        if syncpt_id >= MAX_HARDWARE_SYNCPOINTS {
            tracing::warn!("Host1x: ignoring wait on invalid syncpoint {syncpt_id}");
            return;
        }
        let threshold = self.state.read(LOAD_SYNCPT_PAYLOAD32_OFFSET as i32) as u32;
        // Wait with infinite timeout (matches C# Timeout.InfiniteTimeSpan).
        self.sync_mgr
            .wait_on_syncpoint(syncpt_id, threshold, Duration::from_secs(u64::MAX));
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};

    struct MockSync {
        wait_called: AtomicBool,
        last_syncpt_id: AtomicU32,
        last_threshold: AtomicU32,
    }

    impl MockSync {
        fn new() -> Self {
            Self {
                wait_called: AtomicBool::new(false),
                last_syncpt_id: AtomicU32::new(0),
                last_threshold: AtomicU32::new(0),
            }
        }
    }

    impl SynchronizationManager for MockSync {
        fn increment_syncpoint(&self, _id: u32) -> u32 {
            0
        }
        fn get_syncpoint_value(&self, _id: u32) -> u32 {
            0
        }
        fn wait_on_syncpoint(&self, id: u32, threshold: u32, _timeout: Duration) -> bool {
            self.wait_called.store(true, Ordering::Relaxed);
            self.last_syncpt_id.store(id, Ordering::Relaxed);
            self.last_threshold.store(threshold, Ordering::Relaxed);
            true
        }
    }

    #[test]
    fn wait_syncpt32_triggers_sync_wait() {
        let sync = Arc::new(MockSync::new());
        let sync_dyn: Arc<dyn SynchronizationManager> = Arc::clone(&sync) as _;
        let mut cls = Host1xClass::new(sync_dyn);

        // Load threshold.
        cls.write(LOAD_SYNCPT_PAYLOAD32_OFFSET as i32, 100);
        // Trigger WaitSyncpt32 with syncpt ID = 5.
        cls.write(WAIT_SYNCPT32_OFFSET as i32, 5);

        assert!(sync.wait_called.load(Ordering::Relaxed));
        assert_eq!(sync.last_syncpt_id.load(Ordering::Relaxed), 5);
        assert_eq!(sync.last_threshold.load(Ordering::Relaxed), 100);
    }

    #[test]
    fn wait_syncpt32_ignores_ids_out_of_range() {
        let sync = Arc::new(MockSync::new());
        let sync_dyn: Arc<dyn SynchronizationManager> = Arc::clone(&sync) as _;
        let mut cls = Host1xClass::new(sync_dyn);
        cls.write(LOAD_SYNCPT_PAYLOAD32_OFFSET as i32, 100);

        for id in 192..=255 {
            cls.write(WAIT_SYNCPT32_OFFSET as i32, id);
            assert!(!sync.wait_called.load(Ordering::Relaxed), "syncpoint {id}");
        }
        cls.write(WAIT_SYNCPT32_OFFSET as i32, 191);
        assert!(sync.wait_called.load(Ordering::Relaxed));
        assert_eq!(sync.last_syncpt_id.load(Ordering::Relaxed), 191);
    }

    #[test]
    fn register_read_write_round_trip() {
        let sync: Arc<dyn SynchronizationManager> = Arc::new(MockSync::new());
        let mut cls = Host1xClass::new(sync);

        cls.write(0, 0x42);
        assert_eq!(cls.read(0), 0x42);
    }
}
