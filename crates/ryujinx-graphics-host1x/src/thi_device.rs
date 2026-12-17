// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! THI (Tegra Host Interface) device wrapper.
//!
//! Wraps any `IDeviceState` device and adds syncpoint increment handling.
//! Command writes are forwarded to the underlying device.

use std::sync::{Arc, Mutex};

use crate::class_id::ClassId;
use crate::syncpt_incr_manager::SyncptIncrManager;
use ryujinx_graphics_device::{DeviceState, IDeviceState, IDeviceStateWithContext};

/// Register layout for the THI wrapper.
#[repr(C)]
#[derive(Default, Clone, Copy)]
struct ThiRegisters {
    incr_syncpt: i32,
    _reserved_04: i32,
    incr_syncpt_err: i32,
    ctxsw_incr_syncpt: i32,
    _reserved_10: [i32; 4],
    ctxsw: i32,
    _reserved_24: i32,
    cont_syncpt_eof: i32,
    _reserved_2c: [i32; 5],
    method0: i32,
    method1: i32,
    _reserved_48: [i32; 12],
    int_status: i32,
    int_mask: i32,
}

/// Byte offset of `incr_syncpt` field.
const INCR_SYNCPT_OFFSET: usize = 0;
/// Byte offset of `method0` field.
const METHOD0_OFFSET: usize = 0x40;
/// Byte offset of `method1` field.
const METHOD1_OFFSET: usize = 0x44;

/// Inner device storage allowing THI to forward optional context operations.
enum ThiInner {
    Plain(Box<dyn IDeviceState>),
    WithContext(Box<dyn IDeviceStateWithContext>),
}

impl ThiInner {
    fn write(&mut self, offset: i32, data: i32) {
        match self {
            Self::Plain(d) => d.write(offset, data),
            Self::WithContext(d) => d.write(offset, data),
        }
    }
}

/// Tegra Host Interface device wrapper.
///
/// Wraps an inner device and intercepts register writes to handle
/// syncpoint increments and method forwarding.
pub struct ThiDevice {
    #[allow(dead_code)]
    class_id: ClassId,
    device: ThiInner,
    syncpt_incr_mgr: Arc<Mutex<SyncptIncrManager>>,
    state: DeviceState<ThiRegisters>,
    /// Pending syncpoint action handles for deferred increments.
    pending_syncpt_handles: Vec<u32>,
}

impl ThiDevice {
    /// Create a THI wrapper around `device` with shared syncpoint management.
    pub(crate) fn new(
        class_id: ClassId,
        device: Box<dyn IDeviceState>,
        syncpt_incr_mgr: Arc<Mutex<SyncptIncrManager>>,
    ) -> Self {
        Self {
            class_id,
            device: ThiInner::Plain(device),
            syncpt_incr_mgr,
            state: DeviceState::new(),
            pending_syncpt_handles: Vec::new(),
        }
    }

    /// Create a THI wrapper around a context-aware `device`.
    pub(crate) fn new_with_context(
        class_id: ClassId,
        device: Box<dyn IDeviceStateWithContext>,
        syncpt_incr_mgr: Arc<Mutex<SyncptIncrManager>>,
    ) -> Self {
        Self {
            class_id,
            device: ThiInner::WithContext(device),
            syncpt_incr_mgr,
            state: DeviceState::new(),
            pending_syncpt_handles: Vec::new(),
        }
    }

    /// Forward `create_context` to the inner device if it supports contexts.
    pub(crate) fn create_context(&mut self) -> Option<i64> {
        match &mut self.device {
            ThiInner::WithContext(d) => Some(d.create_context()),
            ThiInner::Plain(_) => None,
        }
    }

    /// Forward `destroy_context` to the inner device if it supports contexts.
    pub(crate) fn destroy_context(&mut self, id: i64) {
        if let ThiInner::WithContext(d) = &mut self.device {
            d.destroy_context(id);
        }
    }

    /// Forward `bind_context` to the inner device if it supports contexts.
    pub(crate) fn bind_context(&mut self, id: i64) {
        if let ThiInner::WithContext(d) = &mut self.device {
            d.bind_context(id);
        }
    }

    /// Read a THI register at byte `offset`.
    #[allow(dead_code)]
    pub(crate) fn read(&self, offset: i32) -> i32 {
        self.state.read(offset)
    }

    /// Write to a THI register at byte `offset`.
    ///
    /// Intercepts writes to `IncrSyncpt` and `Method1` to perform
    /// syncpoint operations and method forwarding respectively.
    pub(crate) fn write(&mut self, offset: i32, data: i32) {
        self.state.write(offset, data);

        match offset as usize {
            INCR_SYNCPT_OFFSET => self.handle_incr_syncpt(data),
            METHOD1_OFFSET => self.handle_method1(data),
            _ => {}
        }
    }

    /// Process `IncrSyncpt` write.
    ///
    /// Because `Method1` writes execute synchronously on `self.device` in
    /// command-stream order, all work submitted prior to a deferred
    /// ("increment when done", `condition != 0`) write has already completed by
    /// the time this register write is processed, so we register the handle and
    /// signal it done to preserve strict FIFO syncpoint ordering.
    fn handle_incr_syncpt(&mut self, data: i32) {
        let syncpt_id = (data & 0xFF) as u32;
        let condition = ((data >> 8) & 0xFF) as u32;

        if condition == 0 {
            // Immediate increment.
            if let Ok(mut mgr) = self.syncpt_incr_mgr.lock() {
                mgr.increment(syncpt_id);
            }
        } else {
            // Deferred ("increment when done"): all preceding synchronous
            // Method1 commands have completed, so queue and signal immediately.
            let handle = self
                .syncpt_incr_mgr
                .lock()
                .ok()
                .map(|mut mgr| mgr.increment_when_done(syncpt_id));
            if let Some(handle) = handle {
                self.pending_syncpt_handles.push(handle);
                self.signal_syncpt_done();
            }
        }
    }

    /// Process Method1 write -- forward to underlying device.
    fn handle_method1(&mut self, data: i32) {
        let method_offset = self.state.read(METHOD0_OFFSET as i32);
        let actual_offset = method_offset * 4; // Convert to byte offset.
        self.device.write(actual_offset, data);
    }

    /// Signal the oldest pending deferred syncpoint increment as done.
    pub(crate) fn signal_syncpt_done(&mut self) {
        if !self.pending_syncpt_handles.is_empty() {
            let handle = self.pending_syncpt_handles.remove(0);
            if let Ok(mut mgr) = self.syncpt_incr_mgr.lock() {
                mgr.signal_done(handle);
            }
        }
    }
}
